import argparse
import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path

import torch


def check_environment():
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": version("torchvision"),
        "anomalib": version("anomalib"),
        "streamlit": version("streamlit"),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        report["gpu"] = device.name
        report["gpu_memory_gib"] = round(device.total_memory / 1024**3, 2)
        report["cuda_runtime"] = torch.version.cuda
        torch.ones(2, device="cuda").sum().item()
    print(json.dumps(report, indent=2))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="defect")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check-env")
    for name, help_text in (
        ("benchmark", "Compare calibrated models by category"),
        ("profile", "Measure prediction time and peak memory by category"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--root", type=Path, required=True, help="MVTec AD dataset root")
        command.add_argument("--artifact", type=Path, action="append", required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    aggregate = subparsers.add_parser("benchmark-aggregate", help="Combine benchmark results")
    aggregate.add_argument("--input", type=Path, action="append", required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    models = subparsers.add_parser("model", help="Fit, calibrate and run Anomalib models")
    model_commands = models.add_subparsers(dest="model_command", required=True)
    model_check = model_commands.add_parser("check")
    model_check.add_argument("--config", type=Path, required=True)
    model_fit = model_commands.add_parser("fit")
    model_fit.add_argument("--config", type=Path, required=True)
    model_fit.add_argument("--artifact", type=Path, required=True)
    model_search = model_commands.add_parser("search", help="Select hyperparameters on validation")
    model_search.add_argument("--config", type=Path, required=True)
    model_search.add_argument("--grid", type=Path, required=True)
    model_search.add_argument("--output", type=Path, required=True)
    model_calibration = model_commands.add_parser("calibrate")
    model_calibration.add_argument("--artifact", type=Path, required=True)
    model_calibration.add_argument("--config", type=Path, required=True)
    model_calibration.add_argument("--false-alarm-rate", type=float, default=0.05)
    model_calibration.add_argument("--pixel-false-alarm-rate", type=float, default=0.005)
    for name in ("score", "predict"):
        command = model_commands.add_parser(name)
        command.add_argument("--artifact", type=Path, required=True)
        command.add_argument("--input", dest="source", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    for command in (model_fit, model_search, model_calibration):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    native = subparsers.add_parser("native", help="Earlier native PatchCore experiment")
    native_commands = native.add_subparsers(dest="native_command", required=True)
    training = native_commands.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--run-id", required=True)
    training.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    calibration = native_commands.add_parser("calibrate")
    calibration.add_argument("--artifact", type=Path, required=True)
    calibration.add_argument("--config", type=Path, required=True)
    calibration.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    calibration.add_argument("--false-alarm-rate", type=float, default=0.05)
    calibration.add_argument("--pixel-false-alarm-rate", type=float, default=0.005)
    prediction = native_commands.add_parser("predict")
    prediction.add_argument("--artifact", type=Path, required=True)
    prediction.add_argument("--input", dest="source", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    data = subparsers.add_parser("data")
    commands = data.add_subparsers(dest="data_command", required=True)
    for name in ("validate", "preview"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "preview":
            command.add_argument(
                "--split", choices=("train", "validation", "calibration", "test"), default="test"
            )
            command.add_argument("--output", type=Path, default=Path("artifacts/preview.png"))
            command.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.command == "check-env":
        check_environment()
        return

    import yaml

    from defect_detection.config import load_data_config, load_model_config
    from defect_detection.data.mvtec import make_loader, prepare_data, summarize
    from defect_detection.data.preview import save_preview

    try:
        if args.command == "profile":
            from defect_detection.runtime_profile import profile as run_profile

            report = run_profile(args.root, args.artifact, args.output, args.device)
            print(json.dumps(report, indent=2))
            return
        if args.command in ("benchmark", "benchmark-aggregate"):
            if args.command == "benchmark":
                from defect_detection.benchmark import benchmark as run_benchmark

                result = run_benchmark(args.root, args.artifact, args.output, args.device)
            else:
                from defect_detection.benchmark_result import merge_benchmarks

                result = merge_benchmarks(args.input, args.output)
            report = {
                "output": str(args.output.resolve()),
                "categories": sorted({row.category for row in result.categories}),
                "models": len(result.categories),
            }
            print(json.dumps(report, indent=2))
            return
        if args.command == "model" and args.model_command == "fit":
            from defect_detection.anomalib_pipeline import fit_model

            print(json.dumps(fit_model(args.config, args.artifact, args.device), indent=2))
            return
        if args.command == "model" and args.model_command == "search":
            from defect_detection.search import search_model

            report = search_model(args.config, args.grid, args.output, args.device)
            print(json.dumps(report, indent=2))
            return
        if args.command == "model" and args.model_command == "calibrate":
            from defect_detection.anomalib_pipeline import calibrate_model

            report = calibrate_model(
                args.artifact,
                args.config,
                args.device,
                args.false_alarm_rate,
                args.pixel_false_alarm_rate,
            )
            print(json.dumps(report, indent=2))
            return
        if args.command == "model" and args.model_command in ("score", "predict"):
            from defect_detection.anomalib_pipeline import score_images

            report = score_images(
                args.artifact,
                args.source,
                args.output,
                args.device,
                calibrated=args.model_command == "predict",
            )
            print(json.dumps(report, indent=2))
            return
        if args.command == "model":
            from defect_detection.models.anomalib_models import build_model

            data, settings = load_model_config(args.config)
            torch.manual_seed(data.seed)
            torch.set_num_threads(min(4, torch.get_num_threads()))
            model = build_model(settings, data.image_size, pretrained=False)
            print(
                json.dumps(
                    {
                        "implementation": "anomalib",
                        "class": type(model).__name__,
                        "model": settings,
                        "image_size": data.image_size,
                        "category": data.category,
                        "pretrained_weights": False,
                        "fitted": False,
                    },
                    indent=2,
                )
            )
            return
        if args.command == "native" and args.native_command == "train":
            from defect_detection.pipeline import train

            report = train(args.config, args.run_id, args.artifacts_dir, args.device)
            print(json.dumps(report, indent=2))
            return
        if args.command == "native" and args.native_command == "calibrate":
            from defect_detection.calibration import calibrate

            report = calibrate(
                args.artifact,
                args.config,
                args.device,
                args.false_alarm_rate,
                args.pixel_false_alarm_rate,
            )
            print(json.dumps(report, indent=2))
            return
        if args.command == "native" and args.native_command == "predict":
            from defect_detection.inference import predict

            report = predict(args.artifact, args.source, args.output, args.device)
            print(json.dumps(report, indent=2))
            return
        config = load_data_config(args.config)
        manifest = prepare_data(config)
        if args.data_command == "validate":
            batch = next(iter(make_loader(config, manifest, "train")))
            print(
                json.dumps(
                    {
                        "category": config.category,
                        "manifest": str(config.manifest),
                        "splits": summarize(manifest),
                        "batch_shape": list(batch["image"].shape),
                    },
                    indent=2,
                )
            )
        else:
            save_preview(config, manifest, args.output, args.split, args.limit)
            print(f"Preview saved to {args.output}")
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
