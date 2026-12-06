import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from defect_detection.config import load_model_config
from defect_detection.data.mvtec import prepare_data
from defect_detection.models.anomalib_models import build_model
from defect_detection.search import search_model


@pytest.mark.parametrize(
    ("method", "grid", "base"),
    [
        ("patchcore", {"num_neighbors": [1, 3]}, {"coreset_sampling_ratio": 0.3}),
        ("padim", {"n_features": [5, 10]}, {}),
    ],
)
def test_search_exports_fittable_winner_without_calibration_or_test_images(
    monkeypatch, data_config, tmp_path, method, grid, base
):
    torch.set_num_threads(2)

    def offline_model(settings, image_size, *, pretrained):
        assert pretrained
        return build_model(settings, image_size, pretrained=False)

    monkeypatch.setattr("defect_detection.search.build_model", offline_model)
    manifest = prepare_data(data_config)
    for sample in manifest["samples"]:
        if sample["split"] in ("calibration", "test"):
            (data_config.root / sample["image_path"]).unlink()
            if sample["mask_path"]:
                (data_config.root / sample["mask_path"]).unlink()

    data_path = tmp_path / "data.yaml"
    values = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(data_config).items()
    }
    data_path.write_text(yaml.safe_dump(values))
    config = tmp_path / "model.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data": data_path.name,
                "model": {
                    "name": method,
                    "backbone": "resnet18",
                    "layers": ["layer2", "layer3"],
                    "parameters": base,
                },
            }
        )
    )
    grid_path = tmp_path / "grid.yaml"
    grid_path.write_text(yaml.safe_dump(grid))
    output = tmp_path / "result"
    result = search_model(config, grid_path, output, "cpu")
    assert result["trial_count"] == 2
    selected_data, settings = load_model_config(output / "best.yaml")
    assert selected_data == data_config
    assert settings["parameters"] == result["best"]["parameters"]
    trials = json.loads((output / "results.json").read_text())["trials"]
    assert len(trials) == 2 and all("image_auroc" in trial for trial in trials)
    assert result["best"] == max(
        trials, key=lambda row: (row["image_auroc"], row["pixel_ap"], -row["trial"])
    )
