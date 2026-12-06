import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from defect_detection.anomalib_pipeline import analyze_image, load_model
from defect_detection.calibration import load_calibration

METHODS = ("patchcore", "padim")
PANEL_SIZE = 384
HEADER = 37


def select_examples(predictions: Path) -> dict:
    pairs = defaultdict(dict)
    with predictions.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            pairs[row["image"]][row["method"]] = {
                "label": int(row["label"]),
                "flagged": row["is_anomaly"] == "True",
                "iou": float(row["mask_iou"]) if row["mask_iou"] else None,
            }
    normal, defect, errors = [], [], []
    for path, pair in sorted(pairs.items()):
        if set(pair) != set(METHODS):
            raise ValueError(f"Missing comparison predictions for {path}")
        label = pair["patchcore"]["label"]
        if any(row["label"] != label for row in pair.values()):
            raise ValueError(f"Labels disagree for {path}")
        detections = sum(row["flagged"] for row in pair.values())
        correct = detections if label else len(METHODS) - detections
        mean_iou = sum(row["iou"] or 0.0 for row in pair.values()) / len(METHODS)
        (defect if label else normal).append((correct, mean_iou, path))
        if correct < len(METHODS):
            errors.append((label, int(detections == 1), path))
    selection = {"normal": min(normal, key=lambda item: (-item[0], item[2]))[2]}
    selection["defect"] = min(defect, key=lambda item: (-item[0], -item[1], item[2]))[2]
    errors = [item for item in errors if item[2] not in selection.values()]
    if errors:
        selection["error"] = min(errors, key=lambda item: (-item[0], -item[1], item[2]))[2]
    return {kind: {"image": name, "predictions": pairs[name]} for kind, name in selection.items()}


def overlay(image: Image.Image, mask: Image.Image, color: str) -> Image.Image:
    tint = Image.blend(image, Image.new("RGB", image.size, color), 0.48)
    return Image.composite(tint, image, mask)


def render(root: Path, predictions: Path, artifacts: dict, output: Path, device: str) -> None:
    examples = select_examples(predictions)
    panels = {}
    for kind, example in examples.items():
        path = Path(example["image"])
        with Image.open(root / path) as source:
            image = source.convert("RGB")
        if example["predictions"]["patchcore"]["label"]:
            reference = root / path.parts[0] / "ground_truth" / path.parent.name
            with Image.open(reference / f"{path.stem}_mask.png") as mask:
                mask = mask.convert("L").point(lambda value: 255 if value else 0)
        else:
            mask = Image.new("L", image.size)
        panels[kind] = [
            ("Obraz", image),
            ("Maska referencyjna", overlay(image, mask, "#19a8f2")),
        ]

    for method, title in (("patchcore", "PatchCore"), ("padim", "PaDiM")):
        model, metadata = load_model(artifacts[method], device)
        calibration = load_calibration(artifacts[method], metadata)
        for kind, items in panels.items():
            image = items[0][1]
            _, anomaly_map = analyze_image(model, image, metadata["image_size"])
            mask = Image.fromarray(
                (anomaly_map.numpy() > calibration["pixel_threshold"]).astype("uint8") * 255
            )
            prediction = examples[kind]["predictions"][method]
            label = "anomalia" if prediction["flagged"] else "poprawny"
            items.append((f"{title}: {label}", overlay(image, mask, "#fa272a")))
        del model

    output.mkdir(parents=True, exist_ok=False)
    font = ImageFont.load_default(size=21)
    for kind, items in panels.items():
        mosaic = Image.new("RGB", (len(items) * PANEL_SIZE, PANEL_SIZE + HEADER), "white")
        draw = ImageDraw.Draw(mosaic)
        for index, (heading, source) in enumerate(items):
            picture = source.copy()
            picture.thumbnail((PANEL_SIZE - 8, PANEL_SIZE - 8), Image.Resampling.LANCZOS)
            x = index * PANEL_SIZE + (PANEL_SIZE - picture.width) // 2
            y = HEADER + (PANEL_SIZE - picture.height) // 2
            mosaic.paste(picture, (x, y))
            draw.text(
                (index * PANEL_SIZE + PANEL_SIZE // 2, HEADER // 2),
                heading,
                fill="black",
                font=font,
                anchor="mm",
            )
        mosaic.save(output / f"{kind}.png")
    (output / "examples.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--patchcore", required=True, type=Path)
    parser.add_argument("--padim", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    render(
        args.root,
        args.predictions,
        {name: getattr(args, name) for name in METHODS},
        args.output,
        args.device,
    )


if __name__ == "__main__":
    main()
