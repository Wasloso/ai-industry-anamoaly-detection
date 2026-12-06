import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

from defect_detection.calibration import load_calibration
from defect_detection.config import load_data_config, load_model_config
from defect_detection.data.mvtec import image_tensor, inspect_image, make_loader, prepare_data
from defect_detection.inference import IMAGE_EXTENSIONS, save_outputs
from defect_detection.models.anomalib_models import build_model
from defect_detection.models.artifacts import file_hash, manifest_hash

FORMAT_VERSION = 3


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device(device)


@torch.no_grad()
def fit_batches(model, batches):
    model.train()
    model.model.feature_extractor.eval()
    for batch in batches:
        model.model(model.pre_processor(batch["image"].to(model.device)))
    model.fit()
    model.eval()


def check_fitted(model, method: str) -> None:
    if method == "patchcore":
        bank = model.model.memory_bank
        if (
            bank.ndim != 2
            or not bank.numel()
            or len(bank) < model.model.num_neighbors
            or not torch.isfinite(bank).all()
        ):
            raise ValueError("Invalid PatchCore bank. Check fitting data and coreset settings")
    else:
        gaussian = model.model.gaussian
        for tensor in (gaussian.mean, gaussian.inv_covariance):
            if not tensor.numel() or not torch.isfinite(tensor).all():
                raise ValueError("Invalid PaDiM statistics. Check fitting data")


def save_model(model, path: Path, data, settings: dict, manifest: dict, count: int) -> dict:
    check_fitted(model, settings["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / "artifact"
        staging.mkdir()
        checkpoint = staging / "model.pt"
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
        metadata = {
            "format_version": FORMAT_VERSION,
            "implementation": "anomalib",
            "run_id": path.name,
            "model": settings,
            "image_size": data.image_size,
            "source_category": data.category,
            "seed": data.seed,
            "batch_size": data.batch_size,
            "fitting_images": count,
            "preprocessing": "rgb-pillow-bilinear-imagenet-v1",
            "manifest_sha256": manifest_hash(manifest),
            "model_sha256": file_hash(checkpoint),
            "versions": {
                name: version(name)
                for name in ("anomalib", "torch", "timm", "torchvision", "pillow")
            },
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(path)
    return metadata


def fit_model(config: Path, path: Path, device="auto") -> dict:
    if path.exists():
        raise ValueError(f"Artifact already exists: {path}")
    device = resolve_device(device)
    data, settings = load_model_config(config)
    manifest = prepare_data(data)
    batches = make_loader(data, manifest, "train")
    if len(batches.dataset) < 2:
        raise ValueError("Fitting requires at least two normal images")
    torch.manual_seed(data.seed)
    model = build_model(settings, data.image_size, pretrained=True).to(device)
    fit_batches(model, batches)
    metadata = save_model(model, path, data, settings, manifest, len(batches.dataset))
    return {"artifact": str(path.resolve()), "device": str(device), **metadata}


def load_model(path: Path, device="auto"):
    metadata = json.loads((path / "metadata.json").read_text())
    if (
        metadata.get("format_version") != FORMAT_VERSION
        or metadata.get("implementation") != "anomalib"
        or metadata.get("preprocessing") != "rgb-pillow-bilinear-imagenet-v1"
    ):
        raise ValueError("Unsupported Anomalib artifact. Fit a model with defect model fit")
    if metadata["versions"]["anomalib"] != version("anomalib"):
        raise ValueError("Artifact Anomalib version differs from the installed version")
    checkpoint = path / "model.pt"
    if file_hash(checkpoint) != metadata["model_sha256"]:
        raise ValueError("Model checkpoint does not match its metadata")
    model = build_model(metadata["model"], metadata["image_size"], pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    check_fitted(model, metadata["model"]["name"])
    return model.eval().to(resolve_device(device)), metadata


@torch.inference_mode()
def raw_prediction(model, images: torch.Tensor):
    prediction = model.model(model.pre_processor(images.to(model.device)))
    scores = prediction.pred_score.reshape(-1).cpu()
    maps = prediction.anomaly_map.reshape(len(scores), 1, *images.shape[-2:]).cpu()
    if not torch.isfinite(scores).all() or not torch.isfinite(maps).all():
        raise ValueError("Model returned non-finite predictions")
    return scores, maps


def analyze_image(model, image: Image.Image, image_size: int) -> tuple[float, torch.Tensor]:
    inputs = image_tensor(image, image_size).unsqueeze(0)
    scores, maps = raw_prediction(model, inputs)
    anomaly_map = interpolate(
        maps, size=(image.height, image.width), mode="bilinear", align_corners=False
    )[0, 0]
    return float(scores[0]), anomaly_map


def calibrate_model(
    artifact: Path, config: Path, device="auto", false_alarm_rate=0.05, pixel_false_alarm_rate=0.005
) -> dict:
    if not 0 < false_alarm_rate < 1 or not 0 < pixel_false_alarm_rate < 1:
        raise ValueError("False-alarm rates must be between 0 and 1")
    path = artifact / "calibration.json"
    if path.exists():
        raise ValueError(
            f"Calibration already exists: {path}. Use a separate artifact for a new run"
        )
    metadata_hash = file_hash(artifact / "metadata.json")
    model, metadata = load_model(artifact, device)
    data = load_data_config(config)
    manifest = json.loads((artifact / "manifest.json").read_text())
    if manifest_hash(manifest) != metadata["manifest_sha256"]:
        raise ValueError("Saved manifest does not match this model artifact")
    if (
        data.category != metadata["source_category"]
        or data.image_size != metadata["image_size"]
        or any(
            getattr(data, key) != manifest[key]
            for key in ("seed", "validation_ratio", "calibration_ratio")
        )
    ):
        raise ValueError("Calibration config must match the source category, image size and split")
    samples = [sample for sample in manifest["samples"] if sample["split"] == "calibration"]
    if not samples or any(sample["label"] != 0 or sample["mask_path"] for sample in samples):
        raise ValueError("Calibration requires a non-empty split of held-out normal images")

    scores, maps = [], []
    for sample in samples:
        source = data.root / sample["image_path"]
        if inspect_image(source, "RGB")[2] != sample["image_hash"]:
            raise ValueError(f"Calibration image differs from the saved manifest: {source}")
        with Image.open(source) as image:
            score, anomaly_map = analyze_image(model, image, data.image_size)
        scores.append(score)
        maps.append(anomaly_map.numpy().reshape(-1))
    scores = np.asarray(scores)
    pixels = np.concatenate(maps)
    image_threshold = float(np.quantile(scores, 1 - false_alarm_rate, method="higher"))
    pixel_threshold = float(np.quantile(pixels, 1 - pixel_false_alarm_rate, method="higher"))
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_sha256": metadata["model_sha256"],
        "metadata_sha256": metadata_hash,
        "manifest_sha256": metadata["manifest_sha256"],
        "source_category": data.category,
        "split": "calibration",
        "sample_count": len(samples),
        "sample_ids": [sample["image_path"] for sample in samples],
        "device": str(model.device),
        "false_alarm_rate": false_alarm_rate,
        "pixel_false_alarm_rate": pixel_false_alarm_rate,
        "quantile_method": "higher",
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "observed_image_false_alarm_rate": float(np.mean(scores > image_threshold)),
        "observed_pixel_false_alarm_rate": float(np.mean(pixels > pixel_threshold)),
        "heatmap_max": max(float(pixels.max()), pixel_threshold * 1.5, 1e-12),
    }
    with NamedTemporaryFile(mode="w", dir=artifact, delete=False) as temp:
        staged = Path(temp.name)
    try:
        staged.write_text(json.dumps(result, indent=2) + "\n")
        path.hardlink_to(staged)
    finally:
        staged.unlink()
    return result


def score_images(artifact: Path, source: Path, output: Path, device="auto", *, calibrated=False):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("The output directory must be outside the input folder")
    paths = (
        [source]
        if source.is_file()
        else sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )
    if not paths:
        raise ValueError(f"No images found at {source}")
    model, metadata = load_model(artifact, device)
    calibration = load_calibration(artifact, metadata) if calibrated else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "scores"
        staging.mkdir()
        results = []
        for path in paths:
            with Image.open(path) as original:
                image = original.convert("RGB")
            started = perf_counter()
            score, anomaly_map = analyze_image(model, image, metadata["image_size"])
            analysis_ms = (perf_counter() - started) * 1000
            relative = Path(path.name) if source.is_file() else path.relative_to(source)
            map_path = relative.with_name(relative.name + ".map.npy")
            result = {"image": relative.as_posix(), "score": score, "map": map_path.as_posix()}
            if calibration is None:
                (staging / map_path).parent.mkdir(parents=True, exist_ok=True)
                np.save(staging / map_path, anomaly_map.numpy())
            else:
                files = save_outputs(
                    image, anomaly_map, staging / relative.parent, relative.name, calibration
                )
                result.update(
                    is_anomaly=score > calibration["image_threshold"],
                    analysis_ms=round(analysis_ms, 3),
                    outputs={
                        key: (relative.parent / name).as_posix() for key, name in files.items()
                    },
                )
            results.append(result)
        report = {
            "run_id": metadata["run_id"],
            "method": metadata["model"]["name"],
            "model_sha256": metadata["model_sha256"],
            "source_category": metadata["source_category"],
            "source": str(source.resolve()),
            "results": results,
        }
        if calibration is not None:
            report.update(
                calibration_sha256=file_hash(artifact / "calibration.json"),
                image_threshold=calibration["image_threshold"],
                pixel_threshold=calibration["pixel_threshold"],
            )
        (staging / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(output)
    summary = {"output": str(output.resolve()), "images": len(results), "method": report["method"]}
    if calibration is not None:
        summary["anomalies"] = sum(result["is_anomaly"] for result in results)
    return summary
