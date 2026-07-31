from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from edge_traffic_vision.data.images import (
    ImageValidationResult,
    validate_image_file,
)
from edge_traffic_vision.data.inventory import (
    DatasetInventory,
    build_inventory,
)
from edge_traffic_vision.data.issues import ValidationIssue
from edge_traffic_vision.data.validator import DatasetValidationConfig
from edge_traffic_vision.data.yolo import (
    LabelValidationResult,
    validate_label_file,
)


@dataclass(frozen=True, slots=True)
class DatasetValidationResult:
    """Complete validation result for one dataset."""

    inventory: DatasetInventory
    image_results: tuple[ImageValidationResult, ...]
    label_results: tuple[LabelValidationResult, ...]
    issues: tuple[ValidationIssue, ...]
    class_distribution: tuple[tuple[int, int], ...]

    @property
    def annotation_count(self) -> int:
        """Return the number of parsed annotations."""
        return sum(
            result.annotation_count
            for result in self.label_results
        )

    @property
    def issue_count(self) -> int:
        """Return the total number of validation issues."""
        return len(self.issues)

    @property
    def error_count(self) -> int:
        """Return the number of error-level issues."""
        return sum(
            issue.severity == "error"
            for issue in self.issues
        )

    @property
    def is_valid(self) -> bool:
        """Return whether the complete dataset has no errors."""
        return self.error_count == 0


def _structural_issue(
    *,
    code: str,
    message: str,
    path: Path,
) -> ValidationIssue:
    return ValidationIssue(
        code=code,
        message=message,
        path=path,
    )


def _collect_structural_issues(
    inventory: DatasetInventory,
    config: DatasetValidationConfig,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    if inventory.image_count == 0:
        issues.append(
            _structural_issue(
                code="empty_dataset",
                message="No supported image files were discovered.",
                path=config.dataset.images_directory,
            )
        )

    if config.validation.require_label_for_each_image:
        for key in inventory.missing_label_keys:
            issues.append(
                _structural_issue(
                    code="missing_label",
                    message=(
                        f"Image '{key}' does not have a matching "
                        "YOLO label file."
                    ),
                    path=(
                        config.dataset.labels_directory
                        / f"{key}.txt"
                    ),
                )
            )

    if config.validation.require_image_for_each_label:
        for key in inventory.orphan_label_keys:
            issues.append(
                _structural_issue(
                    code="orphan_label",
                    message=(
                        f"Label '{key}' does not have a matching "
                        "dataset image."
                    ),
                    path=(
                        config.dataset.labels_directory
                        / f"{key}.txt"
                    ),
                )
            )

    for key in inventory.duplicate_image_keys:
        issues.append(
            _structural_issue(
                code="duplicate_image_stem",
                message=(
                    f"Multiple images share the relative stem '{key}'."
                ),
                path=config.dataset.images_directory / key,
            )
        )

    for key in inventory.duplicate_label_keys:
        issues.append(
            _structural_issue(
                code="duplicate_label_stem",
                message=(
                    f"Multiple labels share the relative stem '{key}'."
                ),
                path=config.dataset.labels_directory / key,
            )
        )

    return issues


def run_validation(
    config: DatasetValidationConfig,
) -> DatasetValidationResult:
    """Run complete structural, image, and YOLO label validation."""
    inventory = build_inventory(config)

    image_results = tuple(
        validate_image_file(
            image_path,
            config.validation,
        )
        for image_path in inventory.images
    )

    label_results = tuple(
        validate_label_file(
            label_path,
            config.validation,
            class_count=config.dataset.class_count,
        )
        for label_path in inventory.labels
    )

    issues = _collect_structural_issues(
        inventory,
        config,
    )

    for result in image_results:
        issues.extend(result.issues)

    for result in label_results:
        issues.extend(result.issues)

    class_counts: Counter[int] = Counter()

    for result in label_results:
        for annotation in result.annotations:
            class_counts[annotation.class_id] += 1

    return DatasetValidationResult(
        inventory=inventory,
        image_results=image_results,
        label_results=label_results,
        issues=tuple(issues),
        class_distribution=tuple(
            sorted(class_counts.items())
        ),
    )