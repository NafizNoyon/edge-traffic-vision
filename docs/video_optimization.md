# End-to-End Video Pipeline Optimization

## Audit evidence

A controlled 640 x 360 repeated-frame audit tested ONNX Runtime
thread counts 1, 2, 4, 8, and 16. Each setting used 10 warm-up
runs and 50 measured runs.

| Threads | Total mean | P95 | FPS | Bottleneck |
|---:|---:|---:|---:|---|
| 1 | 25.117 ms | 28.115 ms | 39.81 | Inference |
| 2 | 17.231 ms | 23.765 ms | 58.03 | Inference |
| 4 | 13.267 ms | 15.894 ms | 75.37 | Inference |
| 8 | 11.942 ms | 12.429 ms | 83.74 | Inference |
| 16 | 33.209 ms | 42.960 ms | 30.11 | Postprocessing |

Eight threads remain configured because they produced the best
controlled complete-pipeline mean latency.

## Implemented changes

- Add five configurable warm-up frames.
- Exclude warm-up frames from reported statistics.
- Measure OpenCV frame-decoding latency.
- Measure annotated-video writing latency.
- Preserve processing-only latency.
- Add complete source-to-output latency.
- Replace latency-history copying with running totals.
- Report processed, warm-up, and measured frame counts.
- Fall back to all frames when a source is shorter than warm-up.

## Controlled validation

| Measurement | Result |
|---|---:|
| Frames processed | 40 |
| Frames measured | 35 |
| Total detections | 73 |
| Mean decode latency | 0.2895 ms |
| Mean preprocessing latency | 0.7911 ms |
| Mean inference latency | 8.2303 ms |
| Mean postprocessing latency | 1.3188 ms |
| Mean rendering latency | 0.2413 ms |
| Mean video-writing latency | 1.1832 ms |
| Mean processing latency | 11.7716 ms |
| Processing P95 | 12.7646 ms |
| Processing throughput | 84.95 FPS |
| Mean source-to-output latency | 12.0628 ms |
| Source-to-output P95 | 13.0193 ms |
| Source-to-output throughput | 82.90 FPS |
| Annotated frames decoded | 40 |

## Limitations

- The source repeats one validation image.
- The measurements describe this CPU, resolution, codec, and environment.
- VideoWriter timing may not include final buffered disk flush.
- Real-road, webcam, 720p, 1080p, and long-run testing remain separate.
