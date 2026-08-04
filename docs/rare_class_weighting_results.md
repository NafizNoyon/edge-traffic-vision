# Partial Rare-Class Weighting Experiment

## Objective

This experiment evaluated whether partial inverse-frequency class
weighting could improve rare BDD100K classes without changing the
model architecture, dataset, image size, batch size, seed, or
training duration.

## Controlled setup

- Model: `yolo11n.pt`
- Dataset: balanced 2,000-image training pilot
- Validation images: 500
- Validation annotations: 9,615
- Training epochs: 20
- Image size: 320
- Batch size: 4
- Device: CPU
- Seed: 42
- Class-weight power: `0.25`

The unweighted control used the same settings with
`class_weight_power: 0.0`.

## Verified class weights

| Class | Training annotations | Weight |
|---|---:|---:|
| person | 2,529 | 0.674 |
| rider | 169 | 1.327 |
| car | 19,923 | 0.403 |
| truck | 776 | 0.906 |
| bus | 385 | 1.080 |
| train | 51 | 1.790 |
| motorcycle | 121 | 1.442 |
| bicycle | 194 | 1.282 |
| traffic light | 5,161 | 0.564 |
| traffic sign | 6,519 | 0.532 |

The logged Ultralytics weights matched the independently calculated
weights with a maximum displayed delta of `0.000000`.

## Aggregate validation comparison

| Metric | Unweighted | Weighted | Relative change |
|---|---:|---:|---:|
| Precision | 0.519271 | 0.296902 | -42.82% |
| Recall | 0.144212 | 0.161624 | +12.07% |
| mAP50 | 0.117928 | 0.127260 | +7.91% |
| mAP50-95 | 0.064557 | 0.068613 | +6.28% |

Partial weighting increased recall and mean average precision, but
the aggregate precision decrease was substantial.

## Class-level AP50-95 changes

| Class | Unweighted | Weighted | Delta |
|---|---:|---:|---:|
| motorcycle | 0.00525 | 0.02473 | +0.01948 |
| truck | 0.14351 | 0.15918 | +0.01567 |
| bus | 0.11718 | 0.12989 | +0.01270 |
| rider | 0.01104 | 0.01602 | +0.00498 |
| bicycle | 0.00213 | 0.00591 | +0.00378 |
| train | 0.00000 | 0.00000 | 0.00000 |
| traffic light | 0.01718 | 0.01672 | -0.00046 |
| car | 0.24789 | 0.24402 | -0.00387 |
| person | 0.05249 | 0.04687 | -0.00562 |
| traffic sign | 0.04890 | 0.04279 | -0.00611 |

The intervention improved five underrepresented classes, but train
remained undetected and four common or operationally important
classes lost AP50-95.

## Confidence-threshold sweep

Both checkpoints were evaluated at confidence thresholds from
`0.05` through `0.50`.

| Model | Best threshold | Precision | Recall | Micro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unweighted | 0.20 | 0.5259 | 0.3041 | 0.38537 | 2,924 | 2,636 | 6,691 |
| Weighted | 0.20 | 0.5125 | 0.2970 | 0.37609 | 2,856 | 2,717 | 6,759 |

The weighted checkpoint reduced the best fixed-threshold micro F1
by `0.009284` relative to the unweighted checkpoint.

## Engineering decision

The unweighted 20-epoch checkpoint remains the selected PyTorch
checkpoint for deployment-oriented work.

- Selected checkpoint:
  `reports/training/cpu_balanced_baseline_e20/weights/best.pt`
- Selected initial confidence threshold: `0.20`
- Weighted checkpoint status: controlled ablation result
- Weighted checkpoint is not the deployment default

The weighted result remains useful evidence that partial inverse-
frequency weighting can improve several rare-class AP values, but
it did not improve the tested operating-point F1.

## Reproducibility

```powershell
edge-traffic-train --config configs/training_balanced_weighted_calibration.yaml
edge-traffic-train --config configs/training_balanced_weighted_baseline.yaml
```

Generated checkpoints, plots, validation outputs, and threshold-
sweep reports are intentionally excluded from Git and must be
regenerated locally.
