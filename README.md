# Edge Traffic Vision

An edge-oriented computer vision system for detecting traffic signs, pedestrians, vehicles, and other road objects from images and videos.

## Project Goals

- Fine-tune a lightweight object detection model
- Measure precision, recall, AP50, AP50-95, and mAP
- Generate confusion matrices and class-wise analysis
- Test low-light, blur, and noise robustness
- Benchmark inference latency and FPS
- Export models to ONNX
- Perform TensorRT optimization on an NVIDIA GPU environment
- Package the inference pipeline using Docker

## Current Environment

- Operating System: Windows 11
- Python: 3.12
- Framework: PyTorch and Ultralytics
- Local Device: CPU
- Deployment Runtime: ONNX Runtime

## Development Status

Project environment and repository structure completed.
The next milestone is baseline inference using a pretrained lightweight detector.

## Planned Technology Stack

Python, OpenCV, PyTorch, Ultralytics, NumPy, Pandas, ONNX, ONNX Runtime, TensorRT, Docker, and GitHub Actions.

## Benchmarking

The project includes a reproducible repeated-run inference benchmark.

See [CPU Inference Benchmark](docs/inference_benchmark.md) for the methodology, limitations, reproduction command, and current local CPU result.
