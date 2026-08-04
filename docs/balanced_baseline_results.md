# Balanced BDD100K Baseline Results

## Purpose

This document records the reproducible CPU baseline trained on the
annotation-balanced BDD100K pilot. It provides a controlled reference
for subsequent rare-class, robustness, and deployment experiments.

Generated checkpoints, plots, CSV files, and evaluation reports remain
local artifacts and are intentionally excluded from version control.

## Environment

- Model: YOLO11n
- Ultralytics: 8.4.112
- Python: 3.12.10
- PyTorch: 2.13.0+cpu
- Processor: AMD Ryzen 7 5800H
- Training device: CPU

## Dataset

- Training images: 2,000
- Validation images: 500
- Combined annotations: 45,443
- Validation annotations: 9,615
- Canonical classes: 10
- Annotation imbalance ratio: 378.83

## Training Configuration

- Initial weights: yolo11n.pt
- Epochs: 20
- Image size: 320
- Batch size: 4
- Dataset fraction: 1.0
- Data-loader workers: 0
- Random seed: 42
- Deterministic mode: enabled
- Validation: enabled
- Training plots: enabled

Configuration file:

```text
configs/training_balanced_baseline.yaml
```

## Aggregate Results

| Metric | Value |
|---|---:|
| Best epoch | 20 |
| Runtime | 56.38 minutes |
| Precision | 0.51994 |
| Recall | 0.14416 |
| mAP50 | 0.11819 |
| mAP50-95 | 0.06476 |
| Final training box loss | 1.68536 |
| Final validation box loss | 1.68909 |
| Final training class loss | 1.08117 |
| Final validation class loss | 1.09933 |

The highest mAP50-95 occurred at epoch 20. Aggregate performance was
still improving, but rare-class detection remained inadequate.

## Class-wise Validation Metrics

| ID | Class | Precision | Recall | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|
| 0 | person | 0.2558 | 0.2313 | 0.1480 | 0.0525 |
| 1 | rider | 0.1008 | 0.0260 | 0.0281 | 0.0110 |
| 2 | car | 0.4833 | 0.4697 | 0.4402 | 0.2479 |
| 3 | truck | 0.3730 | 0.2478 | 0.1970 | 0.1435 |
| 4 | bus | 0.2626 | 0.2414 | 0.1501 | 0.1172 |
| 5 | train | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| 6 | motorcycle | 1.0000 | 0.0000 | 0.0144 | 0.0052 |
| 7 | bicycle | 1.0000 | 0.0000 | 0.0115 | 0.0021 |
| 8 | traffic_light | 0.3156 | 0.0968 | 0.0720 | 0.0172 |
| 9 | traffic_sign | 0.4016 | 0.1291 | 0.1179 | 0.0489 |

Precision values of 1.0 with zero recall do not indicate successful
detection. At the evaluated operating point, no correct detections were
produced for train, motorcycle, or bicycle.

## Fixed-threshold Confusion Audit

The corrected numerical confusion audit used confidence threshold 0.25.

| Measurement | Count |
|---|---:|
| Ground-truth objects | 9,615 |
| Correct class detections | 2,640 |
| Background false negatives | 6,784 |
| Background false positives | 1,544 |
| Class-to-class confusions | 191 |

Approximately 70.56 percent of ground-truth objects were missed as
background. Class-to-class confusion represented approximately
1.99 percent of the ground-truth objects.

The dominant baseline failure is missed detection rather than incorrect
classification between the canonical classes.

## Important Confusion Patterns

| True class | Predicted class | Count |
|---|---|---:|
| truck | car | 44 |
| bus | car | 20 |
| rider | person | 18 |
| truck | bus | 18 |
| motorcycle | car | 17 |
| bus | truck | 13 |
| car | truck | 9 |
| bicycle | person | 8 |
| person | rider | 7 |
| car | bus | 7 |

## Engineering Decision

This run is frozen as the unweighted baseline.

The next controlled experiment will retain the same dataset, initial
YOLO11n weights, random seed, image size, batch size, and epoch count.
Only a partial rare-class loss-weighting policy will be introduced.

This design permits a direct baseline-versus-weighted comparison.
Sampling or image-resolution changes will be considered separately.

## Reproducibility

Run readiness analysis:

```powershell
edge-traffic-train --config configs/training_balanced_baseline.yaml --preflight-only
```

Run the complete baseline:

```powershell
edge-traffic-train --config configs/training_balanced_baseline.yaml
```

Generated artifacts are written under:

```text
reports/training/cpu_balanced_baseline_e20/
```

The generated artifacts are excluded from Git by repository policy.
