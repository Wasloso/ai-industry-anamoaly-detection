import json
import logging
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from anomalib.metrics import AUPRO
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.functional import interpolate

from defect_detection.anomalib_pipeline import (
    FORMAT_VERSION,
    load_model,
    raw_prediction,
    resolve_device,
)
from defect_detection.benchmark_result import METHODS, BenchmarkResult, CategoryMetrics, write_csv
from defect_detection.calibration import load_calibration
from defect_detection.config import DataConfig
from defect_detection.data.mvtec import build_manifest, make_loader
from defect_detection.inference import save_outputs
from defect_detection.models.artifacts import file_hash, manifest_hash

FPR_LIMIT = 0.30
WARMUP = 3


def collect_pairs(root: Path, artifacts: list[Path]) -> dict:
    if not artifacts:
        raise ValueError("Supply at least one pair of calibrated artifacts")
    categories = {}
    for artifact in artifacts:
        metadata = json.loads((artifact / "metadata.json").read_text())
        if metadata.get("format_version") != FORMAT_VERSION or (
            metadata.get("implementation") != "anomalib"
        ):
            raise ValueError(f"Expected a current Anomalib artifact: {artifact}")
        category, method = metadata["source_category"], metadata["model"]["name"]
        if method not in METHODS:
            raise ValueError(f"Unsupported benchmark method: {method}")
        pair = categories.setdefault(category, {})
        if method in pair:
            raise ValueError(f"Multiple {method} artifacts supplied for {category}")
        manifest = json.loads((artifact / "manifest.json").read_text())
        if (
            manifest["category"] != category
            or manifest_hash(manifest) != metadata["manifest_sha256"]
        ):
            raise ValueError(f"Manifest does not match artifact: {artifact}")
        calibration = load_calibration(artifact, metadata)
        expected = [s["image_path"] for s in manifest["samples"] if s["split"] == "calibration"]
        if (
            calibration["manifest_sha256"] != metadata["manifest_sha256"]
            or calibration["source_category"] != category
            or calibration["split"] != "calibration"
            or not expected
            or calibration["sample_ids"] != expected
        ):
            raise ValueError(f"Calibration does not match the saved split: {artifact}")
        pair[method] = (artifact, metadata, manifest, calibration)

    for category, pair in categories.items():
        if set(pair) != set(METHODS):
            raise ValueError(f"Supply one PatchCore and one PaDiM artifact for {category}")
        artifact, metadata, manifest, calibration = pair["patchcore"]
        _, other, other_manifest, other_calibration = pair["padim"]
        if manifest != other_manifest or metadata["image_size"] != other["image_size"]:
            raise ValueError(f"Both models must use the same split and image size for {category}")
        if any(
            calibration[key] != other_calibration[key]
            for key in ("false_alarm_rate", "pixel_false_alarm_rate", "quantile_method")
        ):
            raise ValueError(f"Both models must use the same calibration protocol for {category}")
        config = DataConfig(
            root,
            category,
            artifact / "manifest.json",
            image_size=metadata["image_size"],
            batch_size=1,
            seed=manifest["seed"],
            validation_ratio=manifest["validation_ratio"],
            calibration_ratio=manifest["calibration_ratio"],
        )
        if build_manifest(config) != manifest:
            raise ValueError(f"Local dataset differs from the saved manifest for {category}")
    return categories


def save_example(root, sample, anomaly_map, calibration, folder):
    with Image.open(root / sample["image_path"]) as source:
        image = source.convert("RGB")
    resized = interpolate(
        anomaly_map[None, None],
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    save_outputs(image, resized, folder, "prediction", calibration)
    image.save(folder / "image.png")
    if sample["mask_path"]:
        with Image.open(root / sample["mask_path"]) as mask:
            mask.convert("L").point(lambda value: 255 if value else 0).save(
                folder / "reference.png"
            )
    else:
        Image.new("L", image.size).save(folder / "reference.png")
    return sample["image_path"]


def evaluate(root, pair, output, device):
    artifact, metadata, manifest, calibration = pair
    category, method = metadata["source_category"], metadata["model"]["name"]
    model, _ = load_model(artifact, device)
    data = DataConfig(
        root, category, artifact / "manifest.json", image_size=metadata["image_size"], batch_size=1
    )
    test = make_loader(data, manifest, "test")
    labels = np.asarray([sample["label"] for sample in test.dataset.samples], dtype=bool)
    if not labels.any() or labels.all():
        raise ValueError(f"Test split must include normal and defective images: {category}")
    warmup = next(iter(make_loader(data, manifest, "train")))["image"]
    for _ in range(WARMUP):
        raw_prediction(model, warmup)
    pro = AUPRO(fields=("anomaly_map", "gt_mask"), fpr_limit=FPR_LIMIT)
    samples, examples, times, maps, masks = [], {}, [], [], []
    for sample, batch in zip(test.dataset.samples, test, strict=True):
        start = perf_counter()
        scores, anomaly_maps = raw_prediction(model, batch["image"])
        latency = (perf_counter() - start) * 1000
        score = float(scores[0])
        flagged = score > calibration["image_threshold"]
        pixel_map = anomaly_maps[0, 0]
        truth = batch["mask"][0]
        mask_iou = None
        if truth.any():
            predicted = pixel_map > calibration["pixel_threshold"]
            mask_iou = int((predicted & truth).sum()) / int((predicted | truth).sum())
        pro.update(SimpleNamespace(anomaly_map=pixel_map[None], gt_mask=truth[None]))
        maps.append(pixel_map.numpy())
        masks.append(truth.numpy())
        times.append(latency)
        samples.append(
            {
                "category": category,
                "method": method,
                "image": sample["image_path"],
                "label": sample["label"],
                "score": score,
                "is_anomaly": flagged,
                "mask_iou": mask_iou,
                "inference_ms": latency,
            }
        )
        example = "defect" if sample["label"] else "normal"
        if example not in examples:
            examples[example] = save_example(root, sample, pixel_map, calibration, output / example)
        if flagged != bool(sample["label"]) and "first_error" not in examples:
            examples["first_error"] = save_example(
                root, sample, pixel_map, calibration, output / "first_error"
            )
    image_scores = np.asarray([row["score"] for row in samples])
    flagged = image_scores > calibration["image_threshold"]
    tp = int((flagged & labels).sum())
    fp = int((flagged & ~labels).sum())
    pixels, target = np.concatenate(maps).ravel(), np.concatenate(masks).ravel()
    predicted = pixels > calibration["pixel_threshold"]
    union = int((predicted | target).sum())
    row = CategoryMetrics(
        category=category,
        method=method,
        image_size=metadata["image_size"],
        true_positive=tp,
        false_positive=fp,
        false_negative=int(labels.sum()) - tp,
        true_negative=int((~labels).sum()) - fp,
        image_auroc=float(roc_auc_score(labels, image_scores)),
        image_ap=float(average_precision_score(labels, image_scores)),
        pixel_ap=float(average_precision_score(target, pixels)) if target.any() else None,
        pixel_aupro=float(pro.compute()) if target.any() and not target.all() else None,
        pixel_iou=int((predicted & target).sum()) / union if union else None,
        image_threshold=calibration["image_threshold"],
        pixel_threshold=calibration["pixel_threshold"],
        inference_ms_p50=float(np.median(times)),
        inference_ms_p95=float(np.quantile(times, 0.95)),
        checkpoint_bytes=(artifact / "model.pt").stat().st_size,
    )
    provenance = {
        "artifact": str(artifact.resolve()),
        "model": metadata,
        "calibration": calibration,
        "calibration_sha256": file_hash(artifact / "calibration.json"),
        "examples": examples,
    }
    return row, samples, provenance


def benchmark(root: Path, artifacts: list[Path], output: Path, device="auto") -> BenchmarkResult:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    device = str(resolve_device(device))
    categories = collect_pairs(root.resolve(), artifacts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "benchmark"
        staging.mkdir()
        rows, samples, runs = [], [], {}
        for category, pair in sorted(categories.items()):
            runs[category] = {}
            for method, entry in sorted(pair.items()):
                logging.info("Benchmarking %s / %s", category, method)
                row, records, provenance = evaluate(
                    root.resolve(), entry, staging / "examples" / category / method, device
                )
                rows.append(row)
                samples.extend(records)
                runs[category][method] = provenance
        protocol = {
            "device": device,
            "host_architecture": platform.machine(),
            "cpu_threads": torch.get_num_threads(),
            "batch_size": 1,
            "warmup_batches": WARMUP,
            "pixel_grid": "model image_size; nearest-neighbour reference masks",
            "aupro_fpr_limit": FPR_LIMIT,
            "latency": "preprocessing and prediction; excludes image loading and output files",
            "aggregation": "unweighted category macro averages and summed confusion counts",
        }
        if device.startswith("cuda"):
            protocol["gpu"] = torch.cuda.get_device_name()
        report = BenchmarkResult(protocol, tuple(rows), runs)
        report.write(staging)
        write_csv(staging / "predictions.csv", samples)
        staging.rename(output)
    return report
