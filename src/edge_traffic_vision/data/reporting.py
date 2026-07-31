from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from edge_traffic_vision.data.engine import DatasetValidationResult
from edge_traffic_vision.data.issues import ValidationIssue
from edge_traffic_vision.data.validator import DatasetValidationConfig


@dataclass(frozen=True, slots=True)
class ValidationReportPaths:
    """Paths of generated dataset validation reports."""

    json_path: Path
    csv_path: Path


def _path_text(path: Path) -> str:
    return path.resolve().as_posix()


def _timestamp_text(generated_at: datetime) -> str:
    if (
        generated_at.tzinfo is None
        or generated_at.utcoffset() is None
    ):
        raise ValueError(
            "generated_at must be timezone-aware."
        )

    return (
        generated_at.astimezone(UTC)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _issue_payload(
    issue: ValidationIssue,
) -> dict[str, object]:
    return {
        "severity": issue.severity,
        "code": issue.code,
        "path": _path_text(issue.path),
        "line_number": issue.line_number,
        "message": issue.message,
        "raw_line": issue.raw_line,
    }


def build_report_payload(
    result: DatasetValidationResult,
    config: DatasetValidationConfig,
    *,
    generated_at: datetime | None = None,
) -> dict[str, object]:
    """Build a serializable dataset validation report."""
    report_time = generated_at or datetime.now(UTC)

    return {
        "schema_version": 1,
        "generated_at": _timestamp_text(report_time),
        "status": (
            "valid"
            if result.is_valid
            else "invalid"
        ),
        "dataset": {
            "annotation_format": (
                config.dataset.annotation_format
            ),
            "class_count": config.dataset.class_count,
            "images_directory": _path_text(
                config.dataset.images_directory
            ),
            "labels_directory": _path_text(
                config.dataset.labels_directory
            ),
            "matching_strategy": (
                config.dataset.matching_strategy
            ),
        },
        "validation_settings": {
            "require_label_for_each_image": (
                config.validation.require_label_for_each_image
            ),
            "require_image_for_each_label": (
                config.validation.require_image_for_each_label
            ),
            "allow_empty_label_files": (
                config.validation.allow_empty_label_files
            ),
            "verify_image_readability": (
                config.validation.verify_image_readability
            ),
            "check_normalized_coordinates": (
                config.validation.check_normalized_coordinates
            ),
            "check_positive_box_dimensions": (
                config.validation.check_positive_box_dimensions
            ),
            "check_duplicate_annotations": (
                config.validation.check_duplicate_annotations
            ),
            "minimum_image_width": (
                config.validation.minimum_image_width
            ),
            "minimum_image_height": (
                config.validation.minimum_image_height
            ),
            "allowed_image_extensions": list(
                config.validation.allowed_image_extensions
            ),
        },
        "summary": {
            "valid": result.is_valid,
            "image_count": result.inventory.image_count,
            "label_count": result.inventory.label_count,
            "matched_pair_count": (
                result.inventory.matched_count
            ),
            "annotation_count": result.annotation_count,
            "issue_count": result.issue_count,
            "error_count": result.error_count,
            "warning_count": (
                result.issue_count - result.error_count
            ),
        },
        "inventory": {
            "missing_label_keys": list(
                result.inventory.missing_label_keys
            ),
            "orphan_label_keys": list(
                result.inventory.orphan_label_keys
            ),
            "duplicate_image_keys": list(
                result.inventory.duplicate_image_keys
            ),
            "duplicate_label_keys": list(
                result.inventory.duplicate_label_keys
            ),
        },
        "class_distribution": [
            {
                "class_id": class_id,
                "annotation_count": annotation_count,
            }
            for class_id, annotation_count
            in result.class_distribution
        ],
        "issues": [
            _issue_payload(issue)
            for issue in result.issues
        ],
    }


def _render_issue_csv(
    result: DatasetValidationResult,
) -> str:
    buffer = StringIO(newline="")

    fieldnames = (
        "severity",
        "code",
        "path",
        "line_number",
        "message",
        "raw_line",
    )

    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames,
        lineterminator="\n",
    )

    writer.writeheader()

    for issue in result.issues:
        writer.writerow(
            {
                "severity": issue.severity,
                "code": issue.code,
                "path": _path_text(issue.path),
                "line_number": (
                    ""
                    if issue.line_number is None
                    else issue.line_number
                ),
                "message": issue.message,
                "raw_line": issue.raw_line or "",
            }
        )

    return buffer.getvalue()


def _validated_output_path(
    output_directory: Path,
    filename: str,
    *,
    expected_suffix: str,
) -> Path:
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(
            "Report filenames must be simple file names."
        )

    if Path(filename).suffix.casefold() != expected_suffix:
        raise ValueError(
            f"Report filename '{filename}' must end with "
            f"'{expected_suffix}'."
        )

    return output_directory / filename


def _atomic_write_text(
    path: Path,
    content: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_file.write(content)
        temporary_file.flush()
        os.fsync(temporary_file.fileno())
        temporary_path = Path(temporary_file.name)

    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_validation_reports(
    result: DatasetValidationResult,
    config: DatasetValidationConfig,
    *,
    generated_at: datetime | None = None,
) -> ValidationReportPaths:
    """Write atomic JSON and CSV validation reports."""
    output_directory = config.reporting.output_directory

    json_path = _validated_output_path(
        output_directory,
        config.reporting.json_filename,
        expected_suffix=".json",
    )
    csv_path = _validated_output_path(
        output_directory,
        config.reporting.csv_filename,
        expected_suffix=".csv",
    )

    payload = build_report_payload(
        result,
        config,
        generated_at=generated_at,
    )

    json_content = (
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    _atomic_write_text(
        json_path,
        json_content,
    )
    _atomic_write_text(
        csv_path,
        _render_issue_csv(result),
    )

    return ValidationReportPaths(
        json_path=json_path,
        csv_path=csv_path,
    )