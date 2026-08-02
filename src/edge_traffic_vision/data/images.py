from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from edge_traffic_vision.data.issues import ValidationIssue
from edge_traffic_vision.data.validator import ValidationSettings


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Decoded image dimensions and channel count."""

    path: Path
    width: int
    height: int
    channels: int


@dataclass(frozen=True, slots=True)
class ImageValidationResult:
    """Validation result for one dataset image."""

    path: Path
    width: int | None
    height: int | None
    channels: int | None
    issues: tuple[ValidationIssue, ...]

    @property
    def error_count(self) -> int:
        """Return the number of error-level issues."""
        return sum(
            issue.severity == "error"
            for issue in self.issues
        )

    @property
    def is_valid(self) -> bool:
        """Return whether the image has no validation errors."""
        return self.error_count == 0


def _issue(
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


def _decode_image(path: Path) -> np.ndarray | None:
    """Decode an image while supporting Unicode file paths."""
    try:
        encoded_data = np.fromfile(
            str(path),
            dtype=np.uint8,
        )
    except OSError:
        return None

    if encoded_data.size == 0:
        return None

    return cv2.imdecode(
        encoded_data,
        cv2.IMREAD_UNCHANGED,
    )


def read_image_metadata(
    path: str | Path,
) -> ImageMetadata:
    """Decode an image and return its dimensions and channel count."""
    image_path = Path(path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Dataset image not found: {image_path}"
        )

    image = _decode_image(image_path)

    if image is None:
        raise ValueError(
            "Dataset image could not be decoded or is corrupted: "
            f"{image_path}"
        )

    height, width = image.shape[:2]
    channels = (
        1
        if image.ndim == 2
        else int(image.shape[2])
    )

    return ImageMetadata(
        path=image_path,
        width=width,
        height=height,
        channels=channels,
    )


def validate_image_file(
    path: str | Path,
    settings: ValidationSettings,
) -> ImageValidationResult:
    """Validate image readability and minimum dimensions."""
    image_path = Path(path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Dataset image not found: {image_path}"
        )

    if not settings.verify_image_readability:
        return ImageValidationResult(
            path=image_path,
            width=None,
            height=None,
            channels=None,
            issues=(),
        )

    try:
        metadata = read_image_metadata(image_path)
    except ValueError:
        return ImageValidationResult(
            path=image_path,
            width=None,
            height=None,
            channels=None,
            issues=(
                _issue(
                    code="unreadable_image",
                    message=(
                        "The image could not be decoded or is corrupted."
                    ),
                    path=image_path,
                ),
            ),
        )

    width = metadata.width
    height = metadata.height
    channels = metadata.channels

    issues: list[ValidationIssue] = []

    if width < settings.minimum_image_width:
        issues.append(
            _issue(
                code="image_width_below_minimum",
                message=(
                    f"Image width {width}px is below the configured "
                    f"minimum of {settings.minimum_image_width}px."
                ),
                path=image_path,
            )
        )

    if height < settings.minimum_image_height:
        issues.append(
            _issue(
                code="image_height_below_minimum",
                message=(
                    f"Image height {height}px is below the configured "
                    f"minimum of {settings.minimum_image_height}px."
                ),
                path=image_path,
            )
        )

    return ImageValidationResult(
        path=image_path,
        width=width,
        height=height,
        channels=channels,
        issues=tuple(issues),
    )