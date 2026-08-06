# Edge Traffic Vision

Edge Traffic Vision is an edge-oriented computer vision project for detecting
traffic signs, pedestrians, vehicles, and other road objects from images and
videos.

The repository emphasizes reproducibility, automated validation, measurable
performance, and deployment-oriented engineering.


## Release Status

- Package metadata version: `0.1.0`
- Release stage: engineering-preview preparation
- Public GitHub Release: not published
- Continuous road-video validation: pending until a suitable MP4 is supplied
- Repository license: MIT
- Model, dataset, video, and generated report artifacts: not bundled

Release preparation is documented in
[Release Checklist](docs/release_checklist.md), while the proposed
version-specific notes are in
[v0.1.0 Release Notes](docs/releases/v0.1.0.md).

## Project Goals

- Fine-tune a lightweight object-detection model
- Measure precision, recall, AP50, AP50-95, and mAP
- Generate confusion matrices and class-wise analysis
- Evaluate low-light, blur, and noise robustness
- Benchmark inference latency and throughput
- Export models to ONNX
- Evaluate accelerated inference backends
- Package the inference workflow using Docker

## Current Capabilities

- Config-driven Ultralytics baseline inference
- Repeated CPU inference benchmarking
- JSON and CSV benchmark reports
- Ruff linting and Pytest regression tests
- GitHub Actions continuous integration
- Structured dataset lifecycle directories
- Config-driven YOLO dataset validation
- Image readability and minimum-resolution checks
- Image-label pairing and duplicate-stem detection
- YOLO syntax, class, coordinate, dimension, and duplicate checks
- Atomic JSON and CSV dataset-quality reports
- Dataset validation CLI with documented exit codes
- Deterministic BDD100K pilot selection
- Deterministic annotation-balanced rare-class sampling
- Strict BDD100K Detection 2020 annotation parsing
- Native BDD100K-to-YOLO class and box conversion
- Transactional image, label, and manifest writing with rollback
- Dataset ingestion CLI with dry-run and overwrite modes
- Versioned training-readiness reports and CPU smoke-training CLI
- Reproducible ONNX export with graph and runtime validation
- Controlled PyTorch-vs-ONNX Runtime raw-backend benchmarking
- Deterministic severity-based low-light, blur, and noise evaluation
- Config-driven ONNX Runtime video and camera inference
- Warm-up-aware end-to-end video pipeline profiling
- Representative multi-scene 360p, 720p, and 1080p video validation
- CPU-only non-root Docker packaging with CI image validation

## Dataset Ingestion

Verify the complete ingestion plan without writing files:

```powershell
edge-traffic-ingest `
    --config configs/dataset_ingestion.yaml `
    --dry-run
```

Execute the deterministic pilot ingestion:

```powershell
edge-traffic-ingest `
    --config configs/dataset_ingestion.yaml
```

Images, YOLO labels, and the CSV manifest are written transactionally. Existing
outputs are rejected unless the `--overwrite` option is provided.

Validate the generated dataset with:

```powershell
edge-traffic-dataset-check `
    --config configs/dataset_validation_cleaned.yaml
```

See [BDD100K Dataset Ingestion](docs/dataset_ingestion.md) for source
directories, class mappings, transaction behavior, outputs, validation, and
current limitations.

## Annotation-Balanced Pilot

Run the class-aware balanced selector without writing outputs:

```powershell
edge-traffic-ingest --config configs/dataset_ingestion_balanced.yaml --dry-run
```

Materialize and validate the isolated balanced pilot:

```powershell
edge-traffic-ingest --config configs/dataset_ingestion_balanced.yaml
edge-traffic-dataset-check --config configs/dataset_validation_balanced.yaml
```

The verified pilot contains 2,500 images, 45,443 annotations,
and all ten canonical classes. Combined train-class annotations
increase from 5 to 66, while the measured imbalance ratio falls
from 5010.4 to 378.83.
## Training Readiness

Generate dataset-readiness reports without starting training:

    edge-traffic-train --config configs/training_smoke.yaml --preflight-only

Run the verified one-epoch CPU smoke workflow:

    edge-traffic-train --config configs/training_smoke.yaml

The current pilot is technically runnable but severely imbalanced.
Smoke-run metrics verify the training pipeline and must not be treated
as final model-performance measurements.

See [Training Readiness and CPU Smoke Training](docs/training.md) for
configuration, generated reports, verified results, and limitations.

## Dataset Validation

Run the validator with:

```powershell
edge-traffic-dataset-check --config configs/dataset_validation.yaml
```

Exit codes:

- `0`: validation completed without a blocking failure
- `1`: dataset errors were found and `fail_on_error` is enabled
- `2`: configuration, filesystem, YAML, or runtime error

Generated reports:

```text
reports/dataset_validation/validation_report.json
reports/dataset_validation/validation_issues.csv
```

Generated reports are excluded from Git.

See [Dataset Validation](docs/dataset_validation.md) for configuration,
validation rules, reports, limitations, and reproduction commands.

## ONNX Deployment and Backend Benchmark

Export the selected 40-epoch checkpoint with:

```powershell
edge-traffic-export-onnx --config configs/onnx_export.yaml
```

Compare raw PyTorch and ONNX Runtime CPU inference with:

```powershell
edge-traffic-backend-benchmark --config configs/backend_benchmark.yaml
```

The controlled benchmark verified raw numerical parity and measured
a 3.317x mean-latency speedup for ONNX Runtime on the local CPU.

See [ONNX Export and CPU Backend Benchmark](docs/onnx_deployment.md)
for artifact metadata, methodology, results, and limitations.

## Robustness Evaluation

Validate the evaluation plan without writing outputs:

~~~powershell
edge-traffic-robustness --config configs/robustness_evaluation.yaml --preflight-only
~~~

Run the ten-condition evaluation:

~~~powershell
edge-traffic-robustness --config configs/robustness_evaluation.yaml
~~~

The controlled 500-image evaluation found Gaussian noise to be
the largest measured robustness weakness.
Severe Gaussian noise reduced mAP50 by 39.71% and mAP50-95 by 41.24% relative to the clean run.

See [Deterministic Robustness Evaluation](docs/robustness_evaluation.md)
for corruption definitions, reproducibility, results, and limitations.

## ONNX Video Inference

Validate the model and execution plan without opening the source:

~~~powershell
edge-traffic-video --config configs/video_inference.yaml --preflight-only
~~~

Run video or camera inference:

~~~powershell
edge-traffic-video --config configs/video_inference.yaml
~~~

A controlled 12-frame annotated-video smoke test verified decoding,
ONNX Runtime inference, NMS, rendering, MP4 writing, JSON reporting,
and output decoding.
The smoke test measured 7.59 ms mean ONNX inference latency and 52.71 FPS processing throughput.

These measurements describe one repeated-frame local smoke test and
must not be treated as complete real-road application performance.

See [Config-Driven ONNX Video Inference](docs/video_inference.md)
for commands, architecture, smoke-test evidence, and limitations.

## Video Pipeline Optimization

A controlled thread-count audit retained eight ONNX Runtime threads
and identified inference as the dominant component.

The pipeline now excludes five warm-up frames, measures decode and
video-writing latency separately, reports complete source-to-output
throughput, and calculates running FPS using running totals.

See [End-to-End Video Pipeline Optimization](docs/video_optimization.md)
for the audit, implementation, validation, and limitations.

## Representative Multi-Scene Video Validation

The optimized video pipeline was validated using 60 distinct real
BDD100K road images at 360p, 720p, and 1080p.

Each resolution produced and decoded 60 annotated frames, excluded
five warm-up frames, reported 55 measured frames, and preserved
complete component and source-to-output latency statistics.

Detection totals are reported per resolution rather than required to
be identical because source resizing and MP4 encoding alter pixels
before the fixed 320 x 320 detector preprocessing stage.

See [Representative Multi-Scene Video Validation](docs/video_validation.md)
for methodology, measurements, automated checks, interpretation, and
remaining continuous-video limitations.


## Docker Packaging

The CPU-only Docker image packages the ONNX video-inference CLI in
a Python 3.12 slim runtime and executes as a non-root user.

Datasets, ONNX models, manifests, input videos, outputs, and secrets
are excluded from the image and supplied through bind mounts.

GitHub Actions builds the image, runs the CLI help command, validates
runtime imports, verifies the non-root user and writable report path,
and inspects final image metadata.

See [Docker Packaging](docs/docker.md) for build commands, Windows
bind mounts, preflight validation, CI checks, security properties,
and current limitations.

## Benchmarking

The project includes a reproducible repeated-run inference benchmark.

See [CPU Inference Benchmark](docs/inference_benchmark.md) for the methodology,
limitations, reproduction command, and current local CPU result.

## Current Environment

- Operating system: Windows 11
- Python: 3.12
- Frameworks: PyTorch and Ultralytics
- Local execution device: CPU
- Deployment runtime target: ONNX Runtime

## Development Status

Completed milestones:

1. Repository and packaging foundation
2. Baseline inference pipeline
3. Reproducible CPU benchmarking
4. Automated tests and GitHub Actions CI
5. Dataset lifecycle and validation pipeline
6. Deterministic BDD100K ingestion workflow
7. Training-readiness reporting and CPU smoke training
8. Deterministic annotation-balanced BDD100K pilot sampling
9. Controlled balanced baseline fine-tuning and evaluation
10. Confidence-threshold operating-point selection
11. Reproducible ONNX export and artifact validation
12. Controlled PyTorch-vs-ONNX Runtime CPU benchmarking
13. Deterministic severity-based robustness evaluation
14. Config-driven ONNX Runtime video inference
15. Warm-up-aware end-to-end video pipeline optimization
16. Representative multi-scene and resolution video validation
17. CPU-only non-root Docker packaging and CI image validation
18. Versioned release metadata and package-build preparation
19. MIT License and SPDX package metadata

Current milestone:

```text
MIT licensing completed -> continuous road-video validation -> v0.1.0 release decision
```

## Planned Technology Stack

Python, OpenCV, PyTorch, Ultralytics, NumPy, Pandas, ONNX, ONNX Runtime,
TensorRT, Docker, and GitHub Actions.

## License

The source code in this repository is licensed under the
[MIT License](LICENSE).

BDD100K data, trained model artifacts, external videos, and other
third-party resources remain subject to their respective licenses,
access rules, and redistribution terms.
