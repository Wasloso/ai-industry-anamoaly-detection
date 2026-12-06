import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
import yaml

from defect_detection.anomalib_pipeline import calibrate_model, fit_batches, save_model
from defect_detection.benchmark import benchmark
from defect_detection.benchmark_result import BenchmarkResult, CategoryMetrics, merge_benchmarks
from defect_detection.data.mvtec import make_loader, prepare_data
from defect_detection.models.anomalib_models import build_model


def test_benchmark_uses_saved_category_and_requires_both_methods(data_config, tmp_path):
    torch.set_num_threads(2)
    (data_config.root / "bottle").rename(data_config.root / "spacer")
    data = replace(data_config, category="spacer")
    manifest = prepare_data(data)
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(data).items()
            }
        )
    )
    artifacts = []
    for name, parameters in [
        ("patchcore", {"coreset_sampling_ratio": 0.25, "num_neighbors": 3}),
        ("padim", {"n_features": 10}),
    ]:
        settings = {
            "name": name,
            "backbone": "resnet18",
            "layers": ["layer2", "layer3"],
            "parameters": parameters,
        }
        torch.manual_seed(data.seed)
        model = build_model(settings, data.image_size, pretrained=False)
        loader = make_loader(data, manifest, "train")
        fit_batches(model, loader)
        artifact = tmp_path / name
        save_model(model, artifact, data, settings, manifest, len(loader.dataset))
        calibrate_model(artifact, config, "cpu")
        artifacts.append(artifact)

    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Supply one PatchCore and one PaDiM artifact for spacer"):
        benchmark(data.root, artifacts[:1], output, "cpu")
    assert not output.exists()
    summary = benchmark(data.root, artifacts, output, "cpu")
    assert {row.category for row in summary.categories} == {"spacer"}
    assert BenchmarkResult.load(output / "results.json").categories == summary.categories
    result = json.loads((output / "results.json").read_text())
    assert [row["test_images"] for row in result["categories"]] == [2, 2]
    assert all(row["pixel_aupro"] is not None for row in result["categories"])
    with (output / "predictions.csv").open(newline="") as file:
        assert {row["image"] for row in csv.DictReader(file)} == {
            "spacer/test/good/000.png",
            "spacer/test/crack/000.png",
        }
    for row, aggregate in zip(result["categories"], result["aggregate"], strict=True):
        assert aggregate["macro_image_auroc"] == row["image_auroc"]
        assert (
            output / "examples" / "spacer" / row["method"] / "defect" / "prediction.overlay.png"
        ).is_file()


def test_merge_imports_legacy_rows_and_recomputes_macro_and_micro_f1(tmp_path):
    template = CategoryMetrics(
        category="small",
        method="patchcore",
        image_size=256,
        true_positive=1,
        false_positive=0,
        true_negative=1,
        false_negative=0,
        image_auroc=1.0,
        image_ap=1.0,
        pixel_ap=None,
        pixel_aupro=None,
        pixel_iou=None,
        image_threshold=0.5,
        pixel_threshold=0.5,
        inference_ms_p50=4.0,
        inference_ms_p95=5.0,
        checkpoint_bytes=10,
    )

    def write_legacy(path, row):
        rows = [row.to_record(), replace(row, method="padim").to_record()]
        for item in rows:
            del item["f1"]
        path.write_text(
            json.dumps(
                {
                    "protocol": {"device": "cpu"},
                    "categories": rows,
                    "aggregate": [{"macro_f1": 0}],
                    "runs": {row.category: {"patchcore": {}, "padim": {}}},
                }
            )
        )

    small, large = tmp_path / "small.json", tmp_path / "large.json"
    write_legacy(small, template)
    write_legacy(large, replace(template, category="large", true_positive=10, false_negative=10))
    out = tmp_path / "merged"
    results = merge_benchmarks([small, large], out)
    for row in results.to_record()["aggregate"]:
        assert row["macro_f1"] == pytest.approx((1 + 2 / 3) / 2)
        assert row["micro_f1"] == pytest.approx(22 / 32)
    assert BenchmarkResult.load(out / "results.json").source_results == results.source_results
    with pytest.raises(ValueError, match="Duplicate benchmark result"):
        merge_benchmarks([small, small], tmp_path / "duplicate")
