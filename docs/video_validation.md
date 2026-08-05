# Representative Multi-Scene Video Validation

## Purpose

This milestone evaluates the optimized ONNX video pipeline across
changing road scenes and three source resolutions.

## Methodology

- 60 distinct BDD100K validation images were selected deterministically.
- Selected images were evenly distributed through the sorted validation set.
- Source resolutions were 640 x 360, 1280 x 720, and 1920 x 1080.
- Each MP4 contained 60 changing scenes at 30 FPS.
- The configured codec was mp4v.
- Five frames were processed as warm-up.
- Fifty-five frames contributed to latency statistics.
- The ONNX model input remained fixed at 320 x 320.
- Camera access was not attempted.
- Existing completed inference evidence was recovered without rerunning inference.

## Results

| Resolution | Frames | Measured | Detections | Det/frame | Decode | Preprocess | Inference | Postprocess | Render | Write | Processing FPS | Source-to-output FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 360p | 60 | 55 | 630 | 10.500 | 0.3044 ms | 0.7589 ms | 7.5682 ms | 2.5656 ms | 0.5486 ms | 2.8188 ms | 70.09 | 68.62 |
| 720p | 60 | 55 | 634 | 10.567 | 2.1831 ms | 0.8907 ms | 7.6994 ms | 2.6599 ms | 1.5790 ms | 10.2887 ms | 43.24 | 39.51 |
| 1080p | 60 | 55 | 640 | 10.667 | 5.2036 ms | 0.9672 ms | 7.8871 ms | 2.7211 ms | 2.8041 ms | 31.5408 ms | 21.77 | 19.55 |

## Resolution-sensitive detection totals

Detection totals were not required to remain identical between
source resolutions. Each resolution was resized and MP4 encoded
before the fixed 320 x 320 detector preprocessing stage.
Those operations change source pixels and can move confidence values
across the 0.20 threshold or alter NMS outcomes.

- Minimum detection total: 630
- Maximum detection total: 640
- Detection-total range: 10
- Range relative to mean: 1.5756%
- Cross-resolution detection equality required: no

## Automated validation

- All three JSON reports were parsed successfully.
- Every source video decoded exactly 60 frames.
- Every annotated video decoded exactly 60 frames.
- Output dimensions matched each requested resolution.
- Five warm-up and 55 measured frames were verified.
- Decode, preprocessing, inference, postprocessing, rendering,
  writing, processing, and source-to-output metrics were present.
- The top-left processing-FPS overlay was verified by
  programmatic source/output pixel comparison.
- Annotated frames differed from source frames.
- Camera access was not attempted.

## Interpretation

This test provides broader scene and resolution coverage than the
earlier repeated-frame smoke test. It demonstrates that the pipeline
can decode, infer, annotate, encode, report, and decode-check changing
road scenes at 360p, 720p, and 1080p.

## Limitations

- The source is a sequence of distinct real road images, not a
  continuous temporally coherent road recording.
- Scene-to-scene motion, tracking consistency, and frame drops
  under a live stream were not measured.
- Webcam access was not exercised.
- Results describe this CPU, codec, software environment, and model.
- Detection counts are frame-level detections, not unique objects.
- A continuous road-video or webcam test remains a separate
  environment-dependent validation activity.
