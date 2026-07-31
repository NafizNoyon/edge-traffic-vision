# Dataset Validation

## Purpose

The dataset validation pipeline checks structural, image, and YOLO annotation
quality before data is accepted for cleaning, splitting, or model training.

The default configuration file is:

```text
configs/dataset_validation.yaml
```

## Commands

Console command:

```powershell
edge-traffic-dataset-check --config configs/dataset_validation.yaml
```

Equivalent module command:

```powershell
python -m edge_traffic_vision.data.cli --config configs/dataset_validation.yaml
```

## Exit Codes

| Code | Meaning |
|---:|---|
| 0 | Validation completed without a blocking failure |
| 1 | Dataset errors were found and `fail_on_error` is enabled |
| 2 | Configuration, YAML, filesystem, or runtime error |

When `fail_on_error` is false, an invalid dataset is still reported as
`INVALID`, but the process returns exit code `0`.

## Dataset Discovery

Images are discovered recursively using the configured image extensions.
Labels are discovered recursively as `.txt` files.

Image-label matching uses case-insensitive relative paths without extensions.

For example:

```text
images/city_a/frame.jpg
labels/city_a/frame.txt
```

Both files use the matching key `city_a/frame`.

## Validation Checks

The current engine checks:

- missing labels and orphan labels
- duplicate image and label stems
- unreadable or corrupted images
- minimum image width and height
- YOLO field count
- integer, non-negative, and in-range class IDs
- numeric and finite coordinates
- normalized coordinate ranges
- positive bounding-box dimensions
- duplicate annotations
- configurable empty-label-file handling

## Reports

The validator writes:

```text
reports/dataset_validation/validation_report.json
reports/dataset_validation/validation_issues.csv
```

The JSON report includes configuration, summary counts, class distribution, and
complete issue records.

The CSV report contains one row per issue:

```text
severity,code,path,line_number,message,raw_line
```

Report files are written atomically and excluded from Git.

## Current Limitations

- Only YOLO text annotations are supported
- COCO JSON annotations are not supported
- Full box-edge containment is not enforced yet
- Cross-split leakage detection is not implemented
- Image hashing and near-duplicate detection are not implemented
- Dataset cleaning and deterministic splitting are not implemented

## Quality Verification

```powershell
python -m pytest -q
python -m ruff check src tests
git diff --check
```
