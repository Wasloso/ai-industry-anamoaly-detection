# Experiments

## PatchCore on bottles and capsules

Run the comparison with both MVTec AD category folders under the same root:

```bash
uv run --locked python experiments/patchcore_bottle_capsule.py --root data/mvtec_ad --output artifacts/patchcore-bottle-capsule
```

The script fits a bottle-only bank and a shared bottle/capsule bank with 256 feature
vectors each. Each run calibrates on the normal calibration splits of its source
categories. It evaluates each bank on the same official test images, reporting
image AUROC, average precision, false alarms, detected defects, and pixel AP on
256 × 256 maps and reference masks. The output contains both calibrated artifacts,
`results.json`, and example overlays for both categories.

## Earlier experiments

These files preserve previous feasibility work. They are not the new two-model
Anomalib workflow or an accuracy comparison.

- `anomalib_patchcore.py`: the original Anomalib fit/predict wrapper.
- `check_anomalib_models.py`: a historical random-image check of PatchCore and one EfficientAD optimization step.
- `configs/mvtec-bottle-native.yaml`: configuration for the earlier own-PyTorch implementation, still stored in `src/defect_detection/models/` and accessed through `defect native ...`.

Anomalib is now a main dependency; no extra installation flag is needed:

```bash
uv run --locked python experiments/check_anomalib_models.py
```

For the native prototype, see [getting started](../docs/getting-started.md). Its
small synthetic execution check remains `uv run --locked python scripts/check_patchcore.py`.
Neither experiment is required to validate the initial Anomalib configurations.
Datasets, weights and generated artifacts stay outside version control.
