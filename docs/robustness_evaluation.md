# Deterministic Robustness Evaluation

## Purpose

This milestone evaluates the selected 40-epoch road-object detector
under controlled low-light, Gaussian-blur, and Gaussian-noise
conditions.

The workflow provides deterministic corruption generation, preserved
YOLO labels, severity-based validation, JSON and CSV reports, and
clean-baseline-relative degradation measurements.

## Commands

Validate the evaluation plan without generating outputs:

~~~powershell
edge-traffic-robustness --config configs/robustness_evaluation.yaml --preflight-only
~~~

Run the complete evaluation:

~~~powershell
edge-traffic-robustness --config configs/robustness_evaluation.yaml
~~~

## Dataset and model

| Property | Value |
|---|---|
| Model | Selected 40-epoch YOLO11n checkpoint |
| Validation images | 500 |
| Validation labels | 500 |
| Classes | 10 |
| Conditions | 10 total: 1 clean and 9 corrupted |
| Generated corrupted images | 4,500 |
| Base random seed | 42 |

## Evaluation settings

| Setting | Value |
|---|---:|
| Image size | 320 |
| Batch size | 4 |
| Device | CPU |
| Workers | 0 |
| Metric confidence | 0.001 |
| NMS IoU threshold | 0.6 |
| Maximum detections | 300 |

The metric confidence is separate from the selected deployment
operating threshold of 0.20.

## Corruption severities

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|---|---|---|---|
| Low-light factor | 0.70 | 0.45 | 0.25 |
| Gaussian blur | kernel 3, sigma 0.8 | kernel 5, sigma 1.5 | kernel 9, sigma 3.0 |
| Gaussian noise sigma | 8.0 | 16.0 | 32.0 |

Gaussian noise uses a stable SHA-256-derived seed for every image
and condition. The same source path and configuration therefore
produce the same corruption.

Corrupted images are written as lossless PNG files. Original YOLO
labels are copied without geometric changes.

## Condition-level results

| Condition | Severity | Precision | Recall | mAP50 | mAP50-95 | mAP50 drop | mAP50-95 drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 0 | 0.461006 | 0.159277 | 0.144352 | 0.076110 | 0.00% | 0.00% |
| low_light_s1 | 1 | 0.471006 | 0.157160 | 0.142807 | 0.076329 | 1.07% | -0.29% |
| low_light_s2 | 2 | 0.350838 | 0.157826 | 0.138254 | 0.073906 | 4.22% | 2.90% |
| low_light_s3 | 3 | 0.535830 | 0.132082 | 0.125969 | 0.067329 | 12.73% | 11.54% |
| gaussian_blur_s1 | 1 | 0.464015 | 0.156608 | 0.144064 | 0.077321 | 0.20% | -1.59% |
| gaussian_blur_s2 | 2 | 0.438955 | 0.155131 | 0.144652 | 0.077598 | -0.21% | -1.96% |
| gaussian_blur_s3 | 3 | 0.302754 | 0.162160 | 0.142600 | 0.075778 | 1.21% | 0.44% |
| gaussian_noise_s1 | 1 | 0.439754 | 0.145983 | 0.136415 | 0.071637 | 5.50% | 5.88% |
| gaussian_noise_s2 | 2 | 0.287059 | 0.137430 | 0.122047 | 0.063808 | 15.45% | 16.16% |
| gaussian_noise_s3 | 3 | 0.508930 | 0.099788 | 0.087023 | 0.044726 | 39.71% | 41.24% |

## Corruption-family averages

| Corruption | Mean mAP50 | Mean mAP50-95 | Mean mAP50 drop |
|---|---:|---:|---:|
| Low-light | 0.135677 | 0.072521 | 6.01% |
| Gaussian blur | 0.143772 | 0.076899 | 0.40% |
| Gaussian noise | 0.115162 | 0.060057 | 20.22% |

## Main findings

- Clean mAP50: 0.144352.
- Clean mAP50-95: 0.076110.
- Worst condition: gaussian_noise_s3.
- Severe Gaussian noise reduced mAP50 by 39.71% and mAP50-95 by 41.24%.
- Low-light degradation increased consistently with severity.
- Gaussian-noise degradation increased consistently with severity.
- Gaussian-blur performance was not strictly monotonic.

Small metric increases under mild or medium blur must not be treated
as evidence that blur generally improves detection. They may reflect
finite validation-set variation, smoothing, or metric sensitivity.

## Engineering interpretation

The model remained comparatively stable under the tested Gaussian
blur settings and was moderately affected by synthetic low-light.

Gaussian noise was the largest measured robustness weakness.
Future training should prioritize realistic sensor noise, low-light
noise, exposure variation, and corruption-aware augmentation.

## Generated outputs

~~~text
data/interim/robustness_evaluation/
reports/metrics/robustness_evaluation/robustness_summary.json
reports/metrics/robustness_evaluation/robustness_metrics.csv
~~~

Generated corruption datasets and machine-specific reports are
excluded from Git. The committed CLI and configuration reproduce
them locally.

## Limitations

- The evaluation uses one 500-image validation split.
- The corruption conditions are synthetic.
- Motion blur, rain, fog, glare, and compression are not covered.
- Temporal consistency and video-pipeline behavior are not measured.
- Clean images use their original encoding, while corrupted images
  are stored as lossless PNG files.
- The clean metrics differ slightly from the earlier structured
  evaluation because this workflow uses controlled validation settings.
- Robustness results do not remove the baseline model-accuracy limits.
