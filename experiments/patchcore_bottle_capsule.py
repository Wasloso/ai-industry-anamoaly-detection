import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from defect_detection.anomalib_pipeline import (
    analyze_image,
    calibrate_model,
    fit_batches,
    load_model,
    raw_prediction,
    resolve_device,
    save_model,
)
from defect_detection.calibration import load_calibration
from defect_detection.config import DataConfig, load_model_config
from defect_detection.data.mvtec import make_loader, prepare_data
from defect_detection.models.anomalib_models import build_model

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

BANK_SIZE = 256
IMAGE_SIZE = 256
ROOT = Path(__file__).resolve().parents[1]


def fit_trial(data, manifest, settings, output, device):
    train = make_loader(data, manifest, "train")
    # ResNet-18 layer2 produces one feature vector per 8×8 input patch.
    patches = len(train.dataset) * (IMAGE_SIZE // 8) ** 2
    ratio = (BANK_SIZE + 0.25) / patches
    settings = {
        **settings,
        "parameters": {**settings["parameters"], "coreset_sampling_ratio": ratio},
    }
    torch.manual_seed(data.seed)
    model = build_model(settings, data.image_size, pretrained=True).to(device)
    started = perf_counter()
    fit_batches(model, train)
    fit_seconds = perf_counter() - started
    if len(model.model.memory_bank) != BANK_SIZE:
        raise ValueError("Memory bank size differs from the experiment budget")
    artifact = output / data.category
    save_model(model, artifact, data, settings, manifest, len(train.dataset))
    del model
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in asdict(data).items()
    }
    config_path = output / f"{data.category}.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calibration = calibrate_model(artifact, config_path, str(device))
    model, metadata = load_model(artifact, str(device))
    info = {
        "fit_images": len(train.dataset),
        "fit_seconds": fit_seconds,
        "bank_size": BANK_SIZE,
        "artifact_bytes": (artifact / "model.pt").stat().st_size,
        "calibration": calibration,
    }
    return model, load_calibration(artifact, metadata), info


def evaluate(model, calibration, data, manifest):
    scores, labels, maps, masks, rows = [], [], [], [], []
    for batch in make_loader(data, manifest, "test"):
        image_scores, pixel_scores = raw_prediction(model, batch["image"])
        scores.extend(image_scores.tolist())
        labels.extend(batch["label"].tolist())
        maps.append(pixel_scores.numpy().reshape(-1))
        masks.append(batch["mask"].numpy().reshape(-1))
        rows.extend(
            {"image": path, "label": label, "score": score}
            for path, label, score in zip(
                batch["sample_id"], batch["label"].tolist(), image_scores.tolist(), strict=True
            )
        )
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(scores) > calibration["image_threshold"]
    return {
        "normal": int((~labels).sum()),
        "defective": int(labels.sum()),
        "false_alarms": int((flagged & ~labels).sum()),
        "defects_flagged": int((flagged & labels).sum()),
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "pixel_ap_256": float(average_precision_score(np.concatenate(masks), np.concatenate(maps))),
        "samples": rows,
    }


def preview(data, manifest, models, output):
    test = [sample for sample in manifest["samples"] if sample["split"] == "test"]
    examples = [
        min(
            (sample for sample in test if sample["label"] == label),
            key=lambda sample: sample["image_path"],
        )
        for label in (0, 1)
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), layout="constrained")
    for sample, row in zip(examples, axes, strict=True):
        with Image.open(data.root / sample["image_path"]) as source:
            image = source.convert("RGB")
        truth = np.zeros((image.height, image.width), dtype=bool)
        if sample["mask_path"]:
            with Image.open(data.root / sample["mask_path"]) as mask:
                truth = np.asarray(mask.convert("L")) > 0
        panels = [
            ("Oryginał\n" + "/".join(Path(sample["image_path"]).parts[-2:]), None, None),
            ("Maska referencyjna", truth, "deepskyblue"),
        ]
        for name, (model, calibration) in models.items():
            score, anomaly_map = analyze_image(model, image, data.image_size)
            decision = "anomalia" if score > calibration["image_threshold"] else "poprawny"
            panels.append(
                (f"{name}\n{decision}", anomaly_map.numpy() > calibration["pixel_threshold"], "red")
            )
        for ax, (title, mask, color) in zip(row, panels, strict=True):
            ax.imshow(image)
            if mask is not None:
                ax.contourf(mask, levels=[0.5, 1.5], colors=[color], alpha=0.48)
            ax.set_title(title)
            ax.axis("off")
    fig.suptitle(f"MVTec AD · {data.category}")
    fig.savefig(output / f"{data.category}-examples.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = {
        name: DataConfig(args.root.resolve(), name, output / f"{name}-split.json")
        for name in ("bottle", "capsule")
    }
    manifests = {name: prepare_data(config) for name, config in data.items()}
    hashes = [
        {sample["image_hash"] for sample in manifest["samples"]} for manifest in manifests.values()
    ]
    if hashes[0] & hashes[1]:
        raise ValueError("Identical images occur in both source categories")

    _, settings = load_model_config(ROOT / "configs/mvtec-bottle-patchcore.yaml")
    combined = replace(data["bottle"], category="bottle_capsule")
    combined_manifest = {
        **manifests["bottle"],
        "category": combined.category,
        "categories": list(data),
        "samples": manifests["bottle"]["samples"] + manifests["capsule"]["samples"],
    }
    trials = {
        "Tylko butelki": (data["bottle"], manifests["bottle"]),
        "Butelki i kapsułki": (combined, combined_manifest),
    }
    results, models = {}, {}
    for name, (config, manifest) in trials.items():
        model, calibration, info = fit_trial(config, manifest, settings, output, device)
        results[config.category] = info
        models[name] = model, calibration

    for display, (config, _) in trials.items():
        model, calibration = models[display]
        results[config.category]["test"] = {
            name: evaluate(model, calibration, data[name], manifests[name]) for name in data
        }
    for name in data:
        preview(data[name], manifests[name], models, output)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
