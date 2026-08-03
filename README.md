# Edge Traffic Vision

Edge Traffic Vision is an edge-oriented computer vision project for detecting
traffic signs, pedestrians, vehicles, and other road objects from images and
videos.

The repository emphasizes reproducibility, automated validation, measurable
performance, and deployment-oriented engineering.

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

Current milestone:

```text
baseline fine-tuning -> model evaluation -> error analysis
```

## Planned Technology Stack

Python, OpenCV, PyTorch, Ultralytics, NumPy, Pandas, ONNX, ONNX Runtime,
TensorRT, Docker, and GitHub Actions.
