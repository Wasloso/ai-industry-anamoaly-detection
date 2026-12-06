import argparse
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from defect_detection.anomalib_pipeline import load_model, raw_prediction, resolve_device
from defect_detection.data.mvtec import image_tensor
from defect_detection.models.artifacts import manifest_hash

MIB = 1024**2


def peak_rss_bytes() -> int:
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
        raise ValueError("The kernel did not report peak resident memory")
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("page_faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("other_counters", ctypes.c_size_t * 7),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        current = kernel.GetCurrentProcess
        current.argtypes = []
        current.restype = wintypes.HANDLE
        measure = kernel.K32GetProcessMemoryInfo
        measure.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        measure.restype = wintypes.BOOL
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        if not measure(current(), ctypes.byref(counters), counters.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set
    if sys.platform == "darwin":
        from resource import RUSAGE_SELF, getrusage

        return getrusage(RUSAGE_SELF).ru_maxrss
    raise ValueError("Peak resident memory reporting requires Linux, Windows or macOS")


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def profile_model(root: Path, artifact: Path, device_name: str, warmup: int) -> dict:
    device = resolve_device(device_name)
    before_load = peak_rss_bytes()
    model, metadata = load_model(artifact, str(device))
    after_load = peak_rss_bytes()
    manifest = json.loads((artifact / "manifest.json").read_text())
    if manifest_hash(manifest) != metadata["manifest_sha256"]:
        raise ValueError(f"Manifest does not match artifact: {artifact}")
    training = next(sample for sample in manifest["samples"] if sample["split"] == "train")
    test = [sample for sample in manifest["samples"] if sample["split"] == "test"]
    if not test:
        raise ValueError("Profiling requires test images")

    with Image.open(root / training["image_path"]) as image:
        warmup_image = image_tensor(image, metadata["image_size"]).unsqueeze(0)
    for _ in range(warmup):
        raw_prediction(model, warmup_image)
    del warmup_image
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    samples = []
    for sample in test:
        started = perf_counter()
        with Image.open(root / sample["image_path"]) as image:
            inputs = image_tensor(image, metadata["image_size"]).unsqueeze(0)
        ready = perf_counter()
        raw_prediction(model, inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        finished = perf_counter()
        samples.append(
            {
                "category": metadata["source_category"],
                "method": metadata["model"]["name"],
                "image": sample["image_path"],
                "prediction_ms": (finished - ready) * 1000,
                "image_to_prediction_ms": (finished - started) * 1000,
            }
        )
    peak = peak_rss_bytes()
    metrics = {
        "category": metadata["source_category"],
        "method": metadata["model"]["name"],
        "device": str(device),
        "images": len(samples),
        "rss_peak_before_load_mib": before_load / MIB,
        "rss_peak_after_load_mib": after_load / MIB,
        "rss_peak_mib": peak / MIB,
        "cuda_peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / MIB if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / MIB if device.type == "cuda" else None
        ),
        "checkpoint_mib": (artifact / "model.pt").stat().st_size / MIB,
    }
    for key in ("prediction_ms", "image_to_prediction_ms"):
        p50, p95 = np.quantile([sample[key] for sample in samples], [0.50, 0.95])
        metrics[f"{key}_p50"] = float(p50)
        metrics[f"{key}_p95"] = float(p95)
    return {
        "metrics": metrics,
        "samples": samples,
        "artifact": str(artifact.resolve()),
        "model": metadata,
        "host": {
            "platform": platform.platform(),
            "cpu": cpu_model(),
            "torch_threads": torch.get_num_threads(),
            "batch_size": 1,
            "warmup_predictions": warmup,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }


def profile(root: Path, artifacts: list[Path], output: Path, device="auto") -> dict:
    from defect_detection.benchmark import WARMUP, collect_pairs
    from defect_detection.benchmark_result import write_csv

    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    root = root.resolve()
    device = str(resolve_device(device))
    pairs = collect_pairs(root, artifacts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "profile"
        staging.mkdir()
        record = Path(temp) / "worker.json"
        results = []
        for category, methods in sorted(pairs.items()):
            for method, (artifact, _, _, _) in sorted(methods.items()):
                logging.info("Profiling %s / %s in a fresh process", category, method)
                command = [
                    sys.executable,
                    "-m",
                    "defect_detection.runtime_profile",
                    str(root),
                    str(artifact.resolve()),
                    device,
                    str(WARMUP),
                    str(record),
                ]
                try:
                    subprocess.run(command, check=True)
                except subprocess.CalledProcessError as error:
                    raise ValueError(f"Profiling failed for {category} / {method}") from error
                results.append(json.loads(record.read_text()))
                record.unlink()
        metrics = [result["metrics"] for result in results]
        samples = [sample for result in results for sample in result["samples"]]
        protocol = {
            "rss_peak": "lifetime resident memory of a fresh worker, including libraries and model",
            "prediction": "tensor preprocessing, model and return of scores/maps to host",
            "image_to_prediction": "prediction plus reading, decoding and resizing the image",
            "cuda_memory": "PyTorch allocator peaks after warmup; includes model tensors",
            **results[0]["host"],
        }
        runs = [
            {key: value for key, value in result.items() if key != "samples"} for result in results
        ]
        write_csv(staging / "resources.csv", metrics)
        write_csv(staging / "timings.csv", samples)
        report = {"protocol": protocol, "resources": metrics, "runs": runs}
        (staging / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    return {"output": str(output.resolve()), "categories": sorted(pairs), "models": len(metrics)}


def worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("device")
    parser.add_argument("warmup", type=int)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    result = profile_model(args.root, args.artifact, args.device, args.warmup)
    args.record.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    worker()
