from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from edge_traffic_vision.data.issues import ValidationIssue
from edge_traffic_vision.data.validator import ValidationSettings


@dataclass(frozen=True, slots=True)
class YoloAnnotation:
    """One parsed YOLO object-detection annotation."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def as_tuple(self) -> tuple[int, float, float, float, float]:
        """Return a hashable representation of the annotation."""
        return (
            self.class_id,
            self.x_center,
            self.y_center,
            self.width,
            self.height,
        )



@dataclass(frozen=True, slots=True)
class LabelValidationResult:
    """Validation result for one YOLO label file."""

    path: Path
    annotations: tuple[YoloAnnotation, ...]
    issues: tuple[ValidationIssue, ...]

    @property
    def annotation_count(self) -> int:
        """Return the number of syntactically parsed annotations."""
        return len(self.annotations)

    @property
    def error_count(self) -> int:
        """Return the number of error-level issues."""
        return sum(
            issue.severity == "error"
            for issue in self.issues
        )

    @property
    def is_valid(self) -> bool:
        """Return whether the label file has no errors."""
        return self.error_count == 0


def _issue(
    *,
    code: str,
    message: str,
    path: Path,
    line_number: int | None,
    raw_line: str | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        code=code,
        message=message,
        path=path,
        line_number=line_number,
        raw_line=raw_line,
    )


def _validate_class_count(class_count: int | None) -> None:
    if class_count is None:
        return

    if (
        isinstance(class_count, bool)
        or not isinstance(class_count, int)
        or class_count < 1
    ):
        raise ValueError(
            "class_count must be a positive integer or None."
        )


def _parse_annotation(
    *,
    path: Path,
    line_number: int,
    raw_line: str,
) -> tuple[YoloAnnotation | None, tuple[ValidationIssue, ...]]:
    tokens = raw_line.split()

    if len(tokens) != 5:
        return None, (
            _issue(
                code="invalid_field_count",
                message=(
                    "YOLO annotations must contain exactly five values: "
                    "class_id x_center y_center width height."
                ),
                path=path,
                line_number=line_number,
                raw_line=raw_line,
            ),
        )

    try:
        class_id = int(tokens[0])
    except ValueError:
        return None, (
            _issue(
                code="invalid_class_id",
                message="The class ID must be an integer.",
                path=path,
                line_number=line_number,
                raw_line=raw_line,
            ),
        )

    try:
        coordinates = tuple(
            float(token)
            for token in tokens[1:]
        )
    except ValueError:
        return None, (
            _issue(
                code="invalid_coordinate",
                message="All bounding-box coordinates must be numeric.",
                path=path,
                line_number=line_number,
                raw_line=raw_line,
            ),
        )

    if not all(math.isfinite(value) for value in coordinates):
        return None, (
            _issue(
                code="non_finite_coordinate",
                message=(
                    "Bounding-box coordinates must be finite values."
                ),
                path=path,
                line_number=line_number,
                raw_line=raw_line,
            ),
        )

    x_center, y_center, width, height = coordinates

    return (
        YoloAnnotation(
            class_id=class_id,
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height,
        ),
        (),
    )


def validate_label_file(
    path: str | Path,
    settings: ValidationSettings,
    class_count: int | None = None,
) -> LabelValidationResult:
    """Validate one YOLO object-detection label file."""
    label_path = Path(path)
    _validate_class_count(class_count)

    if not label_path.is_file():
        raise FileNotFoundError(
            f"YOLO label file not found: {label_path}"
        )

    try:
        content = label_path.read_text(
            encoding="utf-8-sig",
        )
    except UnicodeDecodeError as error:
        return LabelValidationResult(
            path=label_path,
            annotations=(),
            issues=(
                _issue(
                    code="label_decode_error",
                    message=(
                        "The label file is not valid UTF-8: "
                        f"{error.reason}."
                    ),
                    path=label_path,
                    line_number=None,
                ),
            ),
        )

    non_empty_lines = tuple(
        (line_number, raw_line.strip())
        for line_number, raw_line in enumerate(
            content.splitlines(),
            start=1,
        )
        if raw_line.strip()
    )

    if not non_empty_lines:
        issues: tuple[ValidationIssue, ...] = ()

        if not settings.allow_empty_label_files:
            issues = (
                _issue(
                    code="empty_label_file",
                    message="Empty label files are not allowed.",
                    path=label_path,
                    line_number=None,
                ),
            )

        return LabelValidationResult(
            path=label_path,
            annotations=(),
            issues=issues,
        )

    annotations: list[YoloAnnotation] = []
    issues_list: list[ValidationIssue] = []
    seen_annotations: set[
        tuple[int, float, float, float, float]
    ] = set()

    for line_number, raw_line in non_empty_lines:
        annotation, parsing_issues = _parse_annotation(
            path=label_path,
            line_number=line_number,
            raw_line=raw_line,
        )

        issues_list.extend(parsing_issues)

        if annotation is None:
            continue

        annotations.append(annotation)

        if annotation.class_id < 0:
            issues_list.append(
                _issue(
                    code="negative_class_id",
                    message="The class ID cannot be negative.",
                    path=label_path,
                    line_number=line_number,
                    raw_line=raw_line,
                )
            )

        if (
            class_count is not None
            and annotation.class_id >= class_count
        ):
            issues_list.append(
                _issue(
                    code="class_id_out_of_range",
                    message=(
                        f"Class ID {annotation.class_id} is outside "
                        f"the configured range 0-{class_count - 1}."
                    ),
                    path=label_path,
                    line_number=line_number,
                    raw_line=raw_line,
                )
            )

        coordinates = (
            annotation.x_center,
            annotation.y_center,
            annotation.width,
            annotation.height,
        )

        if (
            settings.check_normalized_coordinates
            and any(
                value < 0.0 or value > 1.0
                for value in coordinates
            )
        ):
            issues_list.append(
                _issue(
                    code="coordinate_out_of_range",
                    message=(
                        "Normalized YOLO coordinates must be "
                        "between 0 and 1."
                    ),
                    path=label_path,
                    line_number=line_number,
                    raw_line=raw_line,
                )
            )

        if (
            settings.check_positive_box_dimensions
            and (
                annotation.width <= 0.0
                or annotation.height <= 0.0
            )
        ):
            issues_list.append(
                _issue(
                    code="non_positive_box_dimensions",
                    message=(
                        "Bounding-box width and height must be positive."
                    ),
                    path=label_path,
                    line_number=line_number,
                    raw_line=raw_line,
                )
            )

        annotation_key = annotation.as_tuple()

        if (
            settings.check_duplicate_annotations
            and annotation_key in seen_annotations
        ):
            issues_list.append(
                _issue(
                    code="duplicate_annotation",
                    message=(
                        "This annotation duplicates an earlier line."
                    ),
                    path=label_path,
                    line_number=line_number,
                    raw_line=raw_line,
                )
            )

        seen_annotations.add(annotation_key)

    return LabelValidationResult(
        path=label_path,
        annotations=tuple(annotations),
        issues=tuple(issues_list),
    )