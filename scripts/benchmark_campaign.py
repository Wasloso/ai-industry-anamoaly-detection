import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from defect_detection.benchmark_result import METHODS, BenchmarkResult, merge_benchmarks, write_csv

PROJECT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def save_status(output, categories, complete, category=None, stage=None, error=None):
    status = {
        "total": len(categories),
        "completed": sorted(complete),
        "current": category,
        "stage": stage,
        "error": error,
    }
    temporary = output / ".status.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "status.json")


def check_space(output: Path, reserve: float) -> None:
    paths = [output]
    if Path("/mnt/c").is_mount():
        paths.append(Path("/mnt/c"))
    for path in paths:
        free = shutil.disk_usage(path).free / GIB
        if free < reserve:
            raise ValueError(f"Only {free:.1f} GiB free at {path}. Reserved {reserve:g} GiB")


def run_stage(work: Path, stage: str, command: list[str]) -> None:
    log = work / f"{stage}.log"
    env = dict(os.environ)
    scratch = work / "scratch"
    scratch.mkdir(exist_ok=True)
    env.update(TMPDIR=str(scratch), MPLCONFIGDIR=str(scratch))
    with log.open("wb") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3500))
            detail = stream.read().decode(errors="replace")
        raise ValueError(f"{stage} exited with {result.returncode}. {detail.rstrip()}")
    log.unlink()


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def validate_exports(path: Path, category: str) -> None:
    result = BenchmarkResult.load(path / "results.json")
    if {row.category for row in result.categories} != {category}:
        raise ValueError(f"Unexpected categories in the export for {category}")
    profile = json.loads((path / "resources" / "results.json").read_text(encoding="utf-8"))
    expected = {name: run["model"]["model_sha256"] for name, run in result.runs[category].items()}
    actual = {run["metrics"]["method"]: run["model"]["model_sha256"] for run in profile["runs"]}
    if expected != actual:
        raise ValueError(f"Resource profile uses different models for {category}")
    predictions = csv_rows(path / "predictions.csv")
    timings = csv_rows(path / "resources" / "timings.csv")
    for key in ("category", "method", "image"):
        if [row[key] for row in predictions] != [row[key] for row in timings]:
            raise ValueError(f"Predictions and resource timings disagree for {category}")
    if len(predictions) != sum(row.normal + row.defective for row in result.categories):
        raise ValueError(f"Missing predictions for {category}")
    examples = json.loads((path / "report-images" / "examples.json").read_text(encoding="utf-8"))
    if not {"normal", "defect"} <= set(examples) or any(
        not (path / "report-images" / f"{name}.png").is_file() for name in examples
    ):
        raise ValueError(f"Missing report images for {category}")


def summarize(output: Path, complete: set[str]) -> None:
    if not complete:
        return
    categories = [output / "categories" / name for name in sorted(complete)]
    with TemporaryDirectory(dir=output, prefix=".summary-") as staging:
        merged = Path(staging) / "summary"
        merge_benchmarks([path / "results.json" for path in categories], merged)
        for name, relative in (
            ("predictions.csv", "predictions.csv"),
            ("resources.csv", "resources/resources.csv"),
            ("timings.csv", "resources/timings.csv"),
        ):
            rows = [row for path in categories for row in csv_rows(path / relative)]
            write_csv(merged / name, rows)
        final = output / "summary"
        final.mkdir(exist_ok=True)
        for path in merged.iterdir():
            path.replace(final / path.name)


def run_category(args, category, categories, complete):
    output = args.output
    work = output / ".work" / category
    work.mkdir(parents=True, exist_ok=True)
    for stale in work.glob("tmp*"):
        if stale.is_dir():
            shutil.rmtree(stale)
    for stale in work.glob(".publish-*"):
        if stale.is_dir():
            shutil.rmtree(stale)
    data_config = args.data_configs / f"mvtec-{category}.yaml"
    cli = [sys.executable, "-m", "defect_detection"]
    artifacts = {name: work / name for name in METHODS}

    def step(stage, command):
        save_status(output, categories, complete, category, stage)
        check_space(output, args.min_free_gib)
        print(f"{category} — {stage}", flush=True)
        run_stage(work, stage, command)

    for method in ("patchcore", "padim"):
        artifact = artifacts[method]
        config = work / f"{method}.yaml"
        template = yaml.safe_load((PROJECT / "configs" / f"mvtec-bottle-{method}.yaml").read_text())
        template["data"] = str(data_config)
        config.write_text(yaml.safe_dump(template), encoding="utf-8")
        if not (artifact / "model.pt").is_file():
            step(
                f"fit-{method}",
                cli
                + [
                    "model",
                    "fit",
                    "--config",
                    str(config),
                    "--artifact",
                    str(artifact),
                    "--device",
                    args.device,
                ],
            )
        if not (artifact / "calibration.json").is_file():
            step(
                f"calibrate-{method}",
                cli
                + [
                    "model",
                    "calibrate",
                    "--config",
                    str(data_config),
                    "--artifact",
                    str(artifact),
                    "--device",
                    args.device,
                ],
            )

    shared = ["--root", str(args.root), "--device", args.device]
    for artifact in artifacts.values():
        shared += ["--artifact", str(artifact)]
    quality = work / "quality"
    if not (quality / "results.json").is_file():
        step("benchmark", cli + ["benchmark", *shared, "--output", str(quality)])
    resource = work / "resources"
    if not (resource / "results.json").is_file():
        step("profile", cli + ["profile", *shared, "--output", str(resource)])
    images = work / "report-images"
    if not (images / "examples.json").is_file():
        if images.is_dir():
            shutil.rmtree(images)
        step(
            "report-images",
            [
                sys.executable,
                str(PROJECT / "scripts" / "benchmark_report_images.py"),
                "--root",
                str(args.root),
                "--predictions",
                str(quality / "predictions.csv"),
                "--patchcore",
                str(artifacts["patchcore"]),
                "--padim",
                str(artifacts["padim"]),
                "--output",
                str(images),
                "--device",
                args.device,
            ],
        )

    with TemporaryDirectory(dir=work, prefix=".publish-") as staging:
        publication = Path(staging) / category
        publication.mkdir()
        for name in ("categories.csv", "aggregate.csv", "predictions.csv", "results.json"):
            shutil.copyfile(quality / name, publication / name)
        shutil.copytree(resource, publication / "resources")
        shutil.copytree(images, publication / "report-images")
        file = publication / "results.json"
        result = json.loads(file.read_text(encoding="utf-8"))
        samples = json.loads((images / "examples.json").read_text(encoding="utf-8"))
        for run in result["runs"][category].values():
            run["checkpoint_retained"] = False
            run["examples"] = {name: sample["image"] for name, sample in samples.items()}
            run["report_images"] = "report-images"
        file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        validate_exports(publication, category)
        publication.rename(output / "categories" / category)
    shutil.rmtree(work)
    print(f"{category} — results saved and temporary models removed", flush=True)


def campaign(args):
    categories = sorted(
        path.name
        for path in args.root.iterdir()
        if path.is_dir() and (path / "train" / "good").is_dir()
    )
    if args.category:
        if set(args.category) - set(categories):
            raise ValueError("A requested category is unavailable")
        categories = sorted(set(args.category))
    if not categories:
        raise ValueError("No MVTec AD categories found")
    for category in categories:
        path = args.data_configs / f"mvtec-{category}.yaml"
        values = yaml.safe_load(path.read_text())
        if values["category"] != category or (path.parent / values["root"]).resolve() != args.root:
            raise ValueError(f"Unexpected dataset root or category in {path}")
    categories.sort(
        key=lambda name: (len(list((args.root / name / "train" / "good").glob("*.png"))), name)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        published = args.output / "categories"
        published.mkdir(exist_ok=True)
        complete = set()
        for path in published.iterdir():
            if path.is_dir():
                validate_exports(path, path.name)
                complete.add(path.name)
                leftover = args.output / ".work" / path.name
                if leftover.is_dir():
                    shutil.rmtree(leftover)
        if complete - set(categories):
            raise ValueError(
                "Resume with all categories already published in this output directory"
            )
        summarize(args.output, complete)
        for category in categories:
            if category in complete:
                continue
            try:
                run_category(args, category, categories, complete)
                complete.add(category)
                summarize(args.output, complete)
            except (ValueError, OSError) as error:
                save_status(args.output, categories, complete, category, "interrupted", str(error))
                raise
        work = args.output / ".work"
        if work.is_dir() and not any(work.iterdir()):
            work.rmdir()
        save_status(args.output, categories, complete, stage="complete")


def main():
    parser = argparse.ArgumentParser(description="Run one low-storage benchmark category at a time")
    parser.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--data-configs", type=Path, default=Path("artifacts/data-configs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", action="append", help="Limit a trial to specific categories")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--min-free-gib", type=float, default=6)
    args = parser.parse_args()
    if args.min_free_gib < 0:
        parser.error("--min-free-gib must be non-negative")
    for name in ("root", "data_configs", "output"):
        setattr(args, name, getattr(args, name).resolve())
    try:
        campaign(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
