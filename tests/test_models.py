import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from defect_detection.anomalib_pipeline import (
    calibrate_model,
    fit_batches,
    load_model,
    raw_prediction,
    save_model,
    score_images,
)
from defect_detection.config import load_model_config
from defect_detection.data.mvtec import make_loader, prepare_data
from defect_detection.models.anomalib_models import build_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name, expected", [("patchcore", "Patchcore"), ("padim", "Padim")])
def test_model_configs_build_with_common_preprocessing(name, expected):
    torch.set_num_threads(2)
    data, settings = load_model_config(ROOT / f"configs/mvtec-bottle-{name}.yaml")
    model = build_model(settings, data.image_size, pretrained=False)
    assert type(model).__name__ == expected
    assert settings["backbone"] == "resnet18"
    assert settings["layers"] == ["layer2", "layer3"]
    assert model.post_processor is None
    image = torch.zeros(1, 3, 20, 24)
    processed = model.pre_processor(image)
    expected_pixel = -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor([0.229, 0.224, 0.225])
    assert processed.shape == (1, 3, data.image_size, data.image_size)
    torch.testing.assert_close(processed[0, :, 0, 0], expected_pixel)


def test_parameters_from_another_method_are_rejected(tmp_path):
    values = yaml.safe_load((ROOT / "configs/mvtec-bottle-patchcore.yaml").read_text())
    values["model"]["parameters"]["n_features"] = 100
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="Unsupported parameters for patchcore"):
        load_model_config(path)


@pytest.mark.parametrize("name", ["patchcore", "padim"])
def test_fitted_model_preserves_scores_and_maps_after_reload(name, data_config, tmp_path):
    torch.set_num_threads(2)
    _, settings = load_model_config(ROOT / f"configs/mvtec-bottle-{name}.yaml")
    if name == "patchcore":
        settings["parameters"]["coreset_sampling_ratio"] = 0.25
    manifest = prepare_data(data_config)
    train = make_loader(data_config, manifest, "train")
    model = build_model(settings, data_config.image_size, pretrained=False)
    fit_batches(model, train)

    images = next(iter(make_loader(data_config, manifest, "validation")))["image"]
    before = raw_prediction(model, images)
    path = tmp_path / name
    save_model(model, path, data_config, settings, manifest, len(train.dataset))
    restored, metadata = load_model(path, "cpu")
    assert metadata["source_category"] == "bottle"
    for expected, actual in zip(before, raw_prediction(restored, images), strict=True):
        torch.testing.assert_close(actual, expected)

    config_path = tmp_path / "data.yaml"
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(data_config).items()
    }
    config_path.write_text(yaml.safe_dump(config))
    test_dir = data_config.root / data_config.category / "test"
    relocated = test_dir.rename(test_dir.with_name("withheld-test"))
    calibrated = calibrate_model(path, config_path, "cpu")
    expected_ids = [
        sample["image_path"] for sample in manifest["samples"] if sample["split"] == "calibration"
    ]
    assert calibrated["sample_ids"] == expected_ids

    output = tmp_path / "prediction"
    score_images(path, relocated / "crack/000.png", output, "cpu", calibrated=True)
    report = json.loads((output / "results.json").read_text())
    result = report["results"][0]
    anomaly_map = np.load(output / result["map"])
    assert anomaly_map.shape == (24, 40)
    with Image.open(output / result["outputs"]["mask"]) as mask:
        np.testing.assert_array_equal(
            np.asarray(mask) > 0, anomaly_map > calibrated["pixel_threshold"]
        )
    assert result["is_anomaly"] == (result["score"] > calibrated["image_threshold"])
