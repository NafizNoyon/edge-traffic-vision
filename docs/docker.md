# Docker Packaging

## Purpose

The Docker image provides a reproducible CPU-only runtime for the
config-driven ONNX video-inference CLI.

The image does not bundle datasets, trained models, manifests, input
videos, generated reports, local environments, or secrets. Those
resources are supplied through bind mounts.

## Runtime design

- Base image: `python:3.12-slim-bookworm`
- Python version: 3.12
- Execution device: CPU
- ONNX provider: `CPUExecutionProvider`
- Runtime user: non-root `appuser`
- Working directory: `/app`
- Model mount: `/app/models/onnx`
- Input mount: `/app/input`
- Output mount: `/app/reports`
- Entry point: `edge-traffic-video`
- Default command: `--help`

The image installs the repository's verified CPU dependency set,
including CPU PyTorch, TorchVision, Ultralytics, OpenCV, NumPy,
ONNX, and ONNX Runtime.

## Build

Run from the repository root:

```powershell
docker build `
    --tag edge-traffic-vision:0.1.0 `
    .
```

Display the packaged CLI help:

```powershell
docker run --rm edge-traffic-vision:0.1.0 --help
```

## Required external artifacts

The host model directory must contain:

```text
edge_traffic_yolo11n_e40.onnx
edge_traffic_yolo11n_e40_manifest.json
```

Prepare host input and output directories:

```powershell
New-Item -ItemType Directory -Force .\docker-input | Out-Null
New-Item -ItemType Directory -Force .\docker-output | Out-Null
```

Place a source video inside `docker-input`, for example:

```text
docker-input/road.mp4
```

## Windows video-inference command

Resolve the Windows host directories:

```powershell
$modelDirectory = (Resolve-Path ".\models\onnx").Path
$inputDirectory = (Resolve-Path ".\docker-input").Path
$outputDirectory = (Resolve-Path ".\docker-output").Path
```

Run inference:

```powershell
docker run --rm `
    --mount "type=bind,source=$modelDirectory,target=/app/models/onnx,readonly" `
    --mount "type=bind,source=$inputDirectory,target=/app/input,readonly" `
    --mount "type=bind,source=$outputDirectory,target=/app/reports" `
    edge-traffic-vision:0.1.0 `
    --config /app/configs/video_inference.yaml `
    --source /app/input/road.mp4 `
    --output /app/reports/road_annotated.mp4 `
    --report /app/reports/road_summary.json `
    --overwrite
```

Generated host files:

```text
docker-output/road_annotated.mp4
docker-output/road_summary.json
```

## Preflight validation

Validate the mounted model without opening an input video:

```powershell
docker run --rm `
    --mount "type=bind,source=$modelDirectory,target=/app/models/onnx,readonly" `
    edge-traffic-vision:0.1.0 `
    --config /app/configs/video_inference.yaml `
    --preflight-only
```

## GitHub Actions validation

CI performs these checks:

1. Build the CPU Docker image.
2. Run the packaged CLI help command.
3. Import OpenCV, NumPy, ONNX Runtime, PyTorch, and Ultralytics.
4. Confirm that the runtime user is not root.
5. Confirm that model, input, and report directories exist.
6. Confirm that the report directory is writable.
7. Inspect image size, configured user, and entry point.

CI does not run model inference because ONNX artifacts are
intentionally excluded from Git and the Docker build context.

## Security and reproducibility

- The container runs as a non-root user.
- Secret and environment files are excluded.
- Datasets, model weights, ONNX artifacts, and reports are excluded.
- The Dockerfile does not use `COPY .`.
- The model directory is documented as read-only.
- Outputs are written to an explicitly mounted report directory.
- CUDA and TensorRT are not included.

## Limitations

- Docker Desktop or another compatible Docker engine is required.
- Docker was not installed in the current local Windows environment,
  so GitHub Actions provides the authoritative image-build result.
- Camera-device forwarding is platform-specific and is not part of
  the generic Windows video-file command.
- Model and input artifacts must be supplied separately.
