from __future__ import annotations

import csv
import json
import math
import platform
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import torch
import ultralytics
import yaml

from edge_traffic_vision.data.filesystem import atomic_write_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True, slots=True)
class ReadinessReportPaths:
    """Paths of generated training-readiness reports."""

    json_path: Path
    csv_path: Path


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(value)

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def _load_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        value = yaml.safe_load(file)

    if not isinstance(value, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")

    return value


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)

    if not isinstance(value, dict):
        raise TypeError(f"Configuration section must be a mapping: {name}")

    return value


def _class_names(value: object) -> dict[int, str]:
    if isinstance(value, list):
        names = {index: str(name) for index, name in enumerate(value)}
    elif isinstance(value, dict):
        names = {int(class_id): str(name) for class_id, name in value.items()}
    else:
        raise TypeError("Dataset names must be a list or mapping.")

    if sorted(names) != list(range(len(names))):
        raise ValueError("Dataset class IDs must be contiguous from zero.")

    if any(not name.strip() for name in names.values()):
        raise ValueError("Dataset class names must be non-empty.")

    return names


def _index_files(paths: list[Path], root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}

    for path in paths:
        key = path.relative_to(root).with_suffix("").as_posix()

        if key in indexed:
            raise ValueError(f"Duplicate dataset key found: {key}")

        indexed[key] = path

    return indexed


def _label_directory(dataset_root: Path, image_value: object) -> Path:
    relative = Path(str(image_value))

    if not relative.parts or relative.parts[0].casefold() != "images":
        raise ValueError("Image split paths must be inside the images directory.")

    return dataset_root / "labels" / Path(*relative.parts[1:])


def _analyze_split(
    split: str,
    image_directory: Path,
    label_directory: Path,
    names: dict[int, str],
) -> dict[str, object]:
    if not image_directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_directory}")

    if not label_directory.is_dir():
        raise FileNotFoundError(f"Label directory not found: {label_directory}")

    image_paths = sorted(
        path
        for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )
    label_paths = sorted(label_directory.rglob("*.txt"))

    image_index = _index_files(image_paths, image_directory)
    label_index = _index_files(label_paths, label_directory)

    if image_index.keys() != label_index.keys():
        missing_labels = sorted(image_index.keys() - label_index.keys())
        missing_images = sorted(label_index.keys() - image_index.keys())
        raise ValueError(
            f"{split} image-label mismatch: "
            f"missing_labels={missing_labels[:5]}, "
            f"missing_images={missing_images[:5]}"
        )

    counts: Counter[int] = Counter()
    empty_label_count = 0

    for label_path in label_paths:
        rows = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if not rows:
            empty_label_count += 1

        for line_number, row in enumerate(rows, start=1):
            fields = row.split()

            if len(fields) != 5:
                raise ValueError(
                    f"Invalid YOLO row in {label_path}, "
                    f"line {line_number}: {row}"
                )

            class_id = int(fields[0])
            coordinates = tuple(float(value) for value in fields[1:])

            if class_id not in names:
                raise ValueError(f"Invalid class ID {class_id} in {label_path}")

            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError(f"Non-finite coordinates in {label_path}")

            x_center, y_center, width, height = coordinates

            if not (
                0.0 <= x_center <= 1.0
                and 0.0 <= y_center <= 1.0
                and 0.0 < width <= 1.0
                and 0.0 < height <= 1.0
            ):
                raise ValueError(f"Invalid normalized coordinates in {label_path}")

            counts[class_id] += 1

    return {
        "image_count": len(image_paths),
        "label_count": len(label_paths),
        "annotation_count": sum(counts.values()),
        "empty_label_count": empty_label_count,
        "class_counts": counts,
    }


def build_readiness_report(
    config_path: str | Path,
) -> tuple[dict[str, object], Path]:
    """Analyze a training dataset and build a versioned readiness report."""
    resolved_config_path = resolve_project_path(config_path)
    config = _load_mapping(resolved_config_path)

    model = _section(config, "model")
    dataset_section = _section(config, "dataset")
    training = _section(config, "training")
    output = _section(config, "output")

    if int(training.get("epochs", 0)) < 1:
        raise ValueError("Training epochs must be at least one.")

    fraction = float(training.get("fraction", 1.0))

    if not 0.0 < fraction <= 1.0:
        raise ValueError("Training fraction must be in the range (0, 1].")

    dataset_yaml = resolve_project_path(str(dataset_section["yaml"]))
    dataset = _load_mapping(dataset_yaml)
    dataset_root = resolve_project_path(str(dataset["path"]))
    names = _class_names(dataset.get("names"))

    split_results: dict[str, dict[str, object]] = {}

    for split in ("train", "val"):
        image_value = dataset[split]
        image_directory = dataset_root / str(image_value)
        label_directory = _label_directory(dataset_root, image_value)
        split_results[split] = _analyze_split(
            split,
            image_directory,
            label_directory,
            names,
        )

    combined_counts: Counter[int] = Counter()

    for result in split_results.values():
        combined_counts.update(result["class_counts"])

    distribution: list[dict[str, object]] = []

    for split, result in split_results.items():
        counts = result["class_counts"]

        for class_id, class_name in names.items():
            distribution.append(
                {
                    "split": split,
                    "class_id": class_id,
                    "class_name": class_name,
                    "annotation_count": counts[class_id],
                }
            )

    for class_id, class_name in names.items():
        distribution.append(
            {
                "split": "combined",
                "class_id": class_id,
                "class_name": class_name,
                "annotation_count": combined_counts[class_id],
            }
        )

    warnings: list[dict[str, object]] = []

    for class_id, class_name in names.items():
        count = combined_counts[class_id]

        if count < 50:
            warnings.append(
                {
                    "code": "rare_class",
                    "class_id": class_id,
                    "class_name": class_name,
                    "annotation_count": count,
                }
            )

    nonzero_counts = [count for count in combined_counts.values() if count > 0]
    imbalance_ratio = max(nonzero_counts) / min(nonzero_counts)

    if imbalance_ratio > 100.0:
        warnings.append(
            {
                "code": "severe_class_imbalance",
                "max_min_ratio": round(imbalance_ratio, 2),
            }
        )

    payload: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": "ready",
        "config_path": resolved_config_path.as_posix(),
        "dataset_yaml": dataset_yaml.as_posix(),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "model": model,
        "training": training,
        "summary": {
            "image_count": sum(
                int(result["image_count"])
                for result in split_results.values()
            ),
            "label_count": sum(
                int(result["label_count"])
                for result in split_results.values()
            ),
            "annotation_count": sum(combined_counts.values()),
            "class_count": len(names),
            "imbalance_ratio": round(imbalance_ratio, 2),
        },
        "splits": {
            split: {
                key: value
                for key, value in result.items()
                if key != "class_counts"
            }
            for split, result in split_results.items()
        },
        "class_distribution": distribution,
        "warnings": warnings,
    }

    output_directory = resolve_project_path(str(output["project_directory"]))
    return payload, output_directory


def write_readiness_reports(
    payload: dict[str, object],
    output_directory: str | Path,
) -> ReadinessReportPaths:
    """Write atomic JSON and CSV training-readiness reports."""
    output_path = Path(output_directory)
    json_path = output_path / "readiness_report.json"
    csv_path = output_path / "class_distribution.csv"

    json_content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    buffer = StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=(
            "split",
            "class_id",
            "class_name",
            "annotation_count",
        ),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(payload["class_distribution"])

    atomic_write_text(json_path, json_content)
    atomic_write_text(csv_path, buffer.getvalue())

    return ReadinessReportPaths(
        json_path=json_path,
        csv_path=csv_path,
    )
