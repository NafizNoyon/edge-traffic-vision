from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class DatasetSettings:
    """Dataset location and annotation settings."""

    annotation_format: str
    images_directory: Path
    labels_directory: Path
    matching_strategy: str
    class_count: int | None


@dataclass(frozen=True, slots=True)
class ValidationSettings:
    """Dataset quality rules."""

    require_label_for_each_image: bool
    require_image_for_each_label: bool
    allow_empty_label_files: bool
    verify_image_readability: bool
    check_normalized_coordinates: bool
    check_positive_box_dimensions: bool
    check_duplicate_annotations: bool
    minimum_image_width: int
    minimum_image_height: int
    allowed_image_extensions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReportingSettings:
    """Validation report output settings."""

    output_directory: Path
    json_filename: str
    csv_filename: str
    fail_on_error: bool


@dataclass(frozen=True, slots=True)
class DatasetValidationConfig:
    """Complete dataset validation configuration."""

    version: int
    dataset: DatasetSettings
    validation: ValidationSettings
    reporting: ReportingSettings


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"'{name}' must be a YAML mapping.")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")
    return value.strip()


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"'{name}' must be a boolean.")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _project_path(value: Any, name: str) -> Path:
    path = Path(_text(value, name))
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: str | Path) -> DatasetValidationConfig:
    """Load and validate a dataset validation YAML file."""
    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset validation configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        root = _mapping(yaml.safe_load(file), "root")

    dataset = _mapping(root.get("dataset"), "dataset")
    validation = _mapping(root.get("validation"), "validation")
    reporting = _mapping(root.get("reporting"), "reporting")

    version = _positive_int(root.get("version"), "version")

    if version != 1:
        raise ValueError(
            f"Unsupported dataset configuration version: {version}"
        )

    annotation_format = _text(
        dataset.get("format"),
        "dataset.format",
    ).lower()

    if annotation_format != "yolo":
        raise ValueError(
            "Only the 'yolo' annotation format is currently supported."
        )

    matching_strategy = _text(
        dataset.get("matching_strategy"),
        "dataset.matching_strategy",
    ).lower()

    if matching_strategy != "filename_stem":
        raise ValueError(
            "Only 'filename_stem' matching is currently supported."
        )

    class_count = dataset.get("class_count")

    if class_count is not None:
        class_count = _positive_int(
            class_count,
            "dataset.class_count",
        )

    extensions = validation.get("allowed_image_extensions")

    if not isinstance(extensions, list) or not extensions:
        raise ValueError(
            "'validation.allowed_image_extensions' must be a non-empty list."
        )

    normalized_extensions = tuple(
        _text(
            item,
            "validation.allowed_image_extensions",
        ).lower()
        for item in extensions
    )

    if any(
        not extension.startswith(".")
        for extension in normalized_extensions
    ):
        raise ValueError(
            "Each allowed image extension must start with '.'."
        )

    return DatasetValidationConfig(
        version=version,
        dataset=DatasetSettings(
            annotation_format=annotation_format,
            images_directory=_project_path(
                dataset.get("images_directory"),
                "dataset.images_directory",
            ),
            labels_directory=_project_path(
                dataset.get("labels_directory"),
                "dataset.labels_directory",
            ),
            matching_strategy=matching_strategy,
            class_count=class_count,
        ),
        validation=ValidationSettings(
            require_label_for_each_image=_boolean(
                validation.get("require_label_for_each_image"),
                "validation.require_label_for_each_image",
            ),
            require_image_for_each_label=_boolean(
                validation.get("require_image_for_each_label"),
                "validation.require_image_for_each_label",
            ),
            allow_empty_label_files=_boolean(
                validation.get("allow_empty_label_files"),
                "validation.allow_empty_label_files",
            ),
            verify_image_readability=_boolean(
                validation.get("verify_image_readability"),
                "validation.verify_image_readability",
            ),
            check_normalized_coordinates=_boolean(
                validation.get("check_normalized_coordinates"),
                "validation.check_normalized_coordinates",
            ),
            check_positive_box_dimensions=_boolean(
                validation.get("check_positive_box_dimensions"),
                "validation.check_positive_box_dimensions",
            ),
            check_duplicate_annotations=_boolean(
                validation.get("check_duplicate_annotations"),
                "validation.check_duplicate_annotations",
            ),
            minimum_image_width=_positive_int(
                validation.get("minimum_image_width"),
                "validation.minimum_image_width",
            ),
            minimum_image_height=_positive_int(
                validation.get("minimum_image_height"),
                "validation.minimum_image_height",
            ),
            allowed_image_extensions=normalized_extensions,
        ),
        reporting=ReportingSettings(
            output_directory=_project_path(
                reporting.get("output_directory"),
                "reporting.output_directory",
            ),
            json_filename=_text(
                reporting.get("json_filename"),
                "reporting.json_filename",
            ),
            csv_filename=_text(
                reporting.get("csv_filename"),
                "reporting.csv_filename",
            ),
            fail_on_error=_boolean(
                reporting.get("fail_on_error"),
                "reporting.fail_on_error",
            ),
        ),
    )