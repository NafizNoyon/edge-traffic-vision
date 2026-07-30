# CPU Inference Benchmark

## Purpose

This benchmark measures repeated road-object inference latency under a controlled local CPU environment. It avoids misleading conclusions from a single inference run.

## Methodology

- Model: YOLO26n COCO-pretrained detector
- Device: CPU
- Input size: 640 pixels
- Input: one image loaded into memory before timing
- Warm-up iterations: 5
- Timed iterations: 30
- Prediction saving: disabled during timing
- Timing source: `time.perf_counter_ns()`

The benchmark records wall-clock, preprocessing, inference, postprocessing, and complete model-pipeline latency for every run.

## Local Environment

| Component | Configuration |
|---|---|
| Processor | AMD Ryzen 7 5800H |
| Physical CPU cores | 8 |
| Logical CPU cores | 16 |
| Memory | 7.406 GB |
| Python | 3.12.10 |
| PyTorch | 2.13.0+cpu |
| Ultralytics | 8.4.112 |
| OpenCV | 5.0.0 |
| PyTorch threads | 8 |

## Controlled Benchmark Result

| Metric | Result |
|---|---:|
| Timed runs | 30 |
| Mean wall-clock latency | 88.012 ms |
| Median wall-clock latency | 88.709 ms |
| Standard deviation | 3.069 ms |
| Minimum latency | 81.834 ms |
| Maximum latency | 94.369 ms |
| P95 latency | 92.025 ms |
| Sequential throughput | 11.362 FPS |
| Stable detection count | 5 |

The coefficient of variation is approximately 3.49%, indicating relatively stable latency across repeated runs.

## Interpretation

The throughput is calculated as:

```text
FPS = 1000 / mean wall-clock latency in milliseconds
```

This is a controlled single-image micro-benchmark. It excludes video decoding, camera capture, disk-based image loading, visualization rendering, prediction-file writing, network transmission, and complete application overhead.

## Reproduction

```powershell
edge-traffic-benchmark --config configs/benchmark.yaml
```

Generated reports:

```text
reports/metrics/cpu_inference_benchmark.json
reports/metrics/cpu_inference_benchmark.csv
```

Generated benchmark reports are excluded from Git because measurements vary across hardware and system conditions.

## Future Benchmarking

Future experiments will compare PyTorch CPU, ONNX Runtime CPU, PyTorch CUDA FP32/FP16, and TensorRT FP32/FP16 under the same warm-up, timing, and consistency policies.
