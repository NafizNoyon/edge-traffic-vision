# Training Readiness and CPU Smoke Training

This document describes the reproducible training-readiness analysis and
CPU smoke-training workflow for the deterministic BDD100K pilot dataset.

## Purpose

The workflow verifies that:

- the YOLO dataset structure is complete
- image and label stems match
- YOLO annotation rows are syntactically valid
- class IDs and normalized coordinates are valid
- per-split and combined class distributions are measurable
- generated reports and model artifacts remain outside version control
- the configured Ultralytics training command completes end to end

The smoke run confirms pipeline functionality. It is not a model-quality
benchmark.

## Dataset Configuration

Dataset descriptor:

    configs/bdd100k_pilot.yaml

Generated dataset root:

    data/interim/cleaned

The validated pilot contains:

- 2,000 training images
- 500 validation images
- 46,009 combined annotations
- 10 canonical road-object classes

## Annotation-Balanced Pilot

Balanced dataset descriptor:

    configs/bdd100k_balanced.yaml

Balanced smoke configuration:

    configs/training_balanced_smoke.yaml

Generated dataset root:

    data/interim/balanced

Verified dataset:

- 2,000 training images
- 500 validation images
- 45,443 combined annotations
- 10 canonical classes
- 66 combined train annotations
- measured imbalance ratio: 378.83

Run readiness analysis without starting training:

    edge-traffic-train --config configs/training_balanced_smoke.yaml --preflight-only
## Readiness Preflight

Generate reports without starting training:

    edge-traffic-train --config configs/training_smoke.yaml --preflight-only

Generated reports:

    reports/training/readiness_report.json
    reports/training/class_distribution.csv

The JSON report records the environment, configuration, dataset summary,
split statistics, class distribution, imbalance ratio, and warnings.

## CPU Smoke Training

Run the configured one-epoch CPU smoke workflow:

    edge-traffic-train --config configs/training_smoke.yaml

Current smoke configuration:

- model: YOLO11n
- device: CPU
- epochs: 1
- image size: 320
- batch size: 4
- workers: 0
- training fraction: 0.02
- deterministic seed: 42
- AMP: disabled
- cache: disabled

## Verified Local Smoke Result

The verified local run used 40 training images and the complete
500-image validation split.

Observed result:

- workflow duration: approximately 57 seconds
- completed epochs: 1
- last checkpoint size: approximately 5.17 MB
- best checkpoint size: approximately 5.17 MB
- training images scanned: 40
- validation images scanned: 500

Generated run artifacts:

    reports/training/cpu_smoke/args.yaml
    reports/training/cpu_smoke/results.csv
    reports/training/cpu_smoke/weights/best.pt
    reports/training/cpu_smoke/weights/last.pt

## Interpretation

The smoke-run metrics must not be presented as final model performance.
Only one epoch and two percent of the training split were used.

The legacy pilot remains available for reproducibility and contains
25,052 cars but only 5 train annotations.

The annotation-balanced pilot increases combined train annotations
to 66 and reduces the measured imbalance ratio to 378.83. This is a
substantial sampling improvement, but the underlying BDD100K source
distribution remains imbalanced.

The balanced pilot is the preferred input for baseline fine-tuning
and subsequent class-wise evaluation.

## Generated-Artifact Policy

Training reports, checkpoints, downloaded weights, and dataset cache
files are excluded from Git.

The repository tracks only source code, tests, dataset descriptors,
training configuration, documentation, and directory placeholders.

## Validation Commands

Run training tests:

    python -m pytest tests/test_training.py -q

Run the complete test suite:

    python -m pytest -q

Run source-quality checks:

    python -m ruff check src tests

## Current Limitations

- The balanced pilot reduces but does not eliminate source imbalance.
- The validation source split contains only 15 train annotations.
- Readiness analysis currently supports YOLO detection labels.
- Initial model downloading requires network access.
- The smoke configuration is intended only for pipeline verification.

## Verified Balanced Baseline Results

The verified 20-epoch CPU baseline, class-wise metrics, fixed-threshold
confusion audit, limitations, and engineering decision are recorded in:

```text
docs/balanced_baseline_results.md
```

The checkpoints and generated evaluation outputs remain excluded from
Git and must be regenerated locally.

## Partial rare-class weighting

The optional `training.class_weight_power` setting is forwarded to
Ultralytics as `cls_pw`.

- Allowed range: `0.0` through `1.0`
- Default when omitted: `0.0`
- `0.0` disables class-frequency weighting
- `1.0` applies full inverse-frequency weighting
- The first controlled experiment uses `0.25`

The one-epoch calibration configuration is:

```text
configs/training_balanced_weighted_calibration.yaml
```

Relative to the unweighted calibration, the only intended training
change is `class_weight_power: 0.25`. The model, dataset, image size,
batch size, device, seed, dataset fraction, and epoch count remain
unchanged.

The calibration run is used to verify:

- the effective class weights printed by Ultralytics
- successful weighted loss initialization
- CPU runtime feasibility
- checkpoint and result generation

Calibration metrics are not treated as final model-quality results.

## Controlled rare-class weighting result

The controlled `class_weight_power: 0.25` experiment increased
recall and aggregate mAP, and improved AP50-95 for motorcycle,
truck, bus, rider, and bicycle.

The same experiment reduced aggregate precision and produced a
lower best fixed-threshold micro F1 than the unweighted checkpoint.

The deployment-oriented selection therefore remains:

- checkpoint: `cpu_balanced_baseline_e20/weights/best.pt`
- initial confidence threshold: `0.20`
- weighted checkpoint: retained as an ablation result

The complete controlled comparison is documented in
[Partial Rare-Class Weighting Experiment](rare_class_weighting_results.md).

## Controlled 40-epoch balanced training result

Extending the controlled balanced baseline from 20 to 40 epochs
increased structured-validation mAP50 by 19.79% and mAP50-95 by
17.11%.

At the best tested confidence threshold of `0.20`, the 40-epoch
checkpoint achieved a micro F1 of `0.40166`, compared with
`0.38537` for the 20-epoch checkpoint.

The deployment-oriented baseline is now:

- checkpoint: `cpu_balanced_baseline_e40/weights/best.pt`
- initial confidence threshold: `0.20`
- image size: `320`
- class weighting: disabled

The full controlled comparison is documented in
[Controlled 40-Epoch Balanced Training Experiment](longer_balanced_training_results.md).
