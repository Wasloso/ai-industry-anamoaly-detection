import csv
import json
import logging
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from defect_detection.anomalib_pipeline import (
    check_fitted,
    fit_batches,
    raw_prediction,
    resolve_device,
)
from defect_detection.config import load_model_config, validate_model_parameters
from defect_detection.data.mvtec import inspect_image, make_loader
from defect_detection.models.anomalib_models import build_model
from defect_detection.models.artifacts import manifest_hash


def grid_parameters(path: Path, model: dict) -> list[dict]:
    grid = yaml.safe_load(path.read_text())
    if not isinstance(grid, dict) or not grid:
        raise ValueError("Search grid must map parameter names to candidate lists")
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"Grid entry {key} must be a non-empty list")
        for value in values:
            validate_model_parameters(model["name"], {key: value})
    return [
        {**model["parameters"], **dict(zip(grid, values, strict=True))}
        for values in product(*(list(dict.fromkeys(values)) for values in grid.values()))
    ]


def search_manifest(data) -> tuple[dict, str]:
    if not data.manifest.is_file():
        raise ValueError("Run defect data validate to create the split manifest before search")
    manifest = json.loads(data.manifest.read_text())
    if manifest.get("dataset") != "mvtec_ad" or any(
        manifest.get(key) != getattr(data, key)
        for key in ("category", "seed", "validation_ratio", "calibration_ratio")
    ):
        raise ValueError("Search config must match the saved dataset split")
    samples = [
        sample for sample in manifest["samples"] if sample["split"] in ("train", "validation")
    ]
    digests = {"train": set(), "validation": set()}
    for sample in samples:
        relative = PurePosixPath(sample["image_path"])
        if (
            relative.parts[:3] != (data.category, "train", "good")
            or len(relative.parts) != 4
            or relative.name == ".."
            or sample["label"] != 0
            or sample["mask_path"] is not None
        ):
            raise ValueError("Search requires only normal training and validation images")
        if inspect_image(data.root / relative, "RGB")[2] != sample["image_hash"]:
            raise ValueError(f"Image differs from the saved split: {relative}")
        digests[sample["split"]].add(sample["image_hash"])
    if len(digests["train"]) < 2 or not digests["validation"]:
        raise ValueError("Search needs two distinct training images and held-out validation images")
    if digests["train"] & digests["validation"]:
        raise ValueError("The search splits share an identical image")
    return {**manifest, "samples": samples}, manifest_hash(manifest)


def validation_pairs(loader, seed: int) -> list:
    rng = np.random.default_rng(seed)
    pairs = []
    for batch in loader:
        for normal in batch["image"]:
            height, width = normal.shape[-2:]
            patch_height = max(1, round(height * rng.uniform(0.04, 0.12)))
            patch_width = max(1, round(width * rng.uniform(0.04, 0.12)))
            top = round((height - patch_height) * rng.uniform(0.25, 0.75))
            left = round((width - patch_width) * rng.uniform(0.25, 0.75))
            box = (slice(top, top + patch_height), slice(left, left + patch_width))
            synthetic = normal.clone()
            patch = synthetic[:, box[0], box[1]]
            target = 0.0 if patch.mean() >= 0.5 else 1.0
            patch.mul_(0.70).add_(target * 0.30)
            mask = torch.zeros((2, height, width), dtype=torch.bool)
            mask[1] = (normal != synthetic).any(dim=0)
            pairs.append((torch.stack([normal, synthetic]), mask))
    return pairs


def validation_metrics(model, pairs: list) -> dict:
    scores, maps, masks = [], [], []
    for images, mask in pairs:
        image_scores, anomaly_maps = raw_prediction(model, images)
        scores.extend(image_scores.tolist())
        maps.append(anomaly_maps.numpy().ravel())
        masks.append(mask.numpy().ravel())
    return {
        "image_auroc": float(roc_auc_score([0, 1] * len(pairs), scores)),
        "pixel_ap": float(average_precision_score(np.concatenate(masks), np.concatenate(maps))),
    }


def search_model(config_path: Path, grid_path: Path, output: Path, device="auto") -> dict:
    if output.exists():
        raise ValueError(f"Search output already exists: {output}")
    data, base = load_model_config(config_path)
    candidates = grid_parameters(grid_path, base)
    manifest, digest = search_manifest(data)
    validation_ids = [s["image_path"] for s in manifest["samples"] if s["split"] == "validation"]
    pairs = validation_pairs(make_loader(data, manifest, "validation"), data.seed)
    device = resolve_device(device)
    rows = []
    for index, parameters in enumerate(candidates, start=1):
        settings = {**base, "parameters": parameters}
        logging.info("Trial %d/%d: %s", index, len(candidates), parameters)
        row = {"trial": index, "parameters": parameters}
        try:
            torch.manual_seed(data.seed)
            model = build_model(settings, data.image_size, pretrained=True).to(device)
            try:
                fit_batches(model, make_loader(data, manifest, "train"))
                check_fitted(model, base["name"])
                row.update(validation_metrics(model, pairs))
            finally:
                del model
        except ValueError as error:
            logging.warning("Trial %d skipped: %s", index, error)
            row["error"] = str(error)
        rows.append(row)
    eligible = [row for row in rows if "image_auroc" in row]
    if not eligible:
        raise ValueError("No search trial produced a valid score")
    best = max(eligible, key=lambda row: (row["image_auroc"], row["pixel_ap"], -row["trial"]))
    report = {
        "method": base["name"],
        "category": data.category,
        "device": str(device),
        "manifest_sha256": digest,
        "seed": data.seed,
        "image_size": data.image_size,
        "backbone": base["backbone"],
        "layers": base["layers"],
        "versions": {name: version(name) for name in ("anomalib", "torch", "timm")},
        "validation_ids": validation_ids,
        "validation_protocol": "normal images paired with a local contrast shift (v1)",
        "selection": ["image_auroc", "pixel_ap", "earliest_trial"],
        "best": best,
        "trials": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "search"
        staging.mkdir()
        data_values = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(data).items()
        }
        (staging / "data.yaml").write_text(yaml.safe_dump(data_values))
        best_config = {
            "data": "data.yaml",
            "model": {**base, "parameters": best["parameters"]},
        }
        (staging / "best.yaml").write_text(yaml.safe_dump(best_config))
        (staging / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        parameter_names = list(candidates[0])
        with (staging / "trials.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, ["trial", *parameter_names, "image_auroc", "pixel_ap", "error"]
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        **row["parameters"],
                        **{key: val for key, val in row.items() if key != "parameters"},
                    }
                )
        staging.rename(output)
    return {
        "output": str(output.resolve()),
        "best_config": str(output.resolve() / "best.yaml"),
        "best": best,
        "trial_count": len(rows),
    }
