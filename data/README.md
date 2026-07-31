# Dataset Lifecycle

This directory stores the complete data lifecycle for Edge Traffic Vision.

## Structure

- `raw/`: original images and annotations; immutable after ingestion
- `interim/`: validated or cleaned intermediate artifacts
- `processed/`: training-ready `train`, `val`, and `test` splits
- `external/`: third-party and smoke-test assets
- `metadata/`: versioned manifests, class maps, and dataset statistics

## Git Policy

Large images, labels, generated splits, and generated reports are excluded from
Git.

Only documentation, approved metadata, manifests, and `.gitkeep` placeholders
should be committed.

## Supported Annotation Format

The current validation engine supports YOLO object-detection text labels.

Each non-empty annotation line must contain:

```text
class_id x_center y_center width height
```

COCO JSON validation is not implemented yet.

## Current Validation Checks

- Recursive image and label discovery
- Relative image-label filename matching
- Missing-label and orphan-label detection
- Duplicate image and label stem detection
- Corrupted or unreadable image detection
- Minimum image width and height
- YOLO field-count validation
- Integer and non-negative class IDs
- Configured class-range validation
- Numeric and finite coordinates
- Normalized coordinate range checks
- Positive bounding-box dimensions
- Duplicate annotation detection
- Configurable empty-label-file policy

## Pipeline

```text
ingest -> validate -> clean -> split -> report -> train
```

The validation stage is implemented. Cleaning, deterministic splitting,
split-leakage detection, and training-data manifests are subsequent milestones.
