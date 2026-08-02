from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.class_schema import ClassSchema
from edge_traffic_vision.data.yolo import YoloAnnotation


@dataclass(frozen=True, slots=True)
class ConvertedYoloAnnotation:
    """One BDD100K label converted to canonical YOLO format."""

    source_label_id: str | None
    source_category: str
    annotation: YoloAnnotation


def _image_dimension(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _validate_box_within_image(
    box: Bdd100kBoundingBox,
    image_width: int,
    image_height: int,
) -> None:
    coordinates = (
        box.x1,
        box.y1,
        box.x2,
        box.y2,
    )

    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Bounding-box coordinates must be finite.")

    if box.x2 <= box.x1 or box.y2 <= box.y1:
        raise ValueError(
            "Bounding box must have positive width and height."
        )

    if box.x1 < 0.0 or box.y1 < 0.0:
        raise ValueError(
            "Bounding box must not start outside the image."
        )

    if box.x2 > image_width or box.y2 > image_height:
        raise ValueError(
            "Bounding box must not extend outside the image."
        )


def convert_bdd100k_label(
    label: Bdd100kDetectionLabel,
    schema: ClassSchema,
    *,
    image_width: int,
    image_height: int,
) -> ConvertedYoloAnnotation:
    """Convert one BDD100K pixel-space label to YOLO format."""
    width = _image_dimension(image_width, "image_width")
    height = _image_dimension(image_height, "image_height")

    if label.category != label.category.lower():
        raise ValueError(
            "BDD100K source category must use lowercase text."
        )

    if label.category in schema.policy.ignored_source_categories:
        raise ValueError(
            "BDD100K category is configured to be ignored: "
            f"{label.category}"
        )

    if label.category not in schema.source_mapping:
        raise ValueError(
            f"Unknown BDD100K category: {label.category}"
        )

    _validate_box_within_image(
        label.box,
        width,
        height,
    )

    box_width = label.box.width
    box_height = label.box.height
    x_center = label.box.x1 + box_width / 2.0
    y_center = label.box.y1 + box_height / 2.0

    annotation = YoloAnnotation(
        class_id=schema.source_mapping[label.category],
        x_center=x_center / width,
        y_center=y_center / height,
        width=box_width / width,
        height=box_height / height,
    )

    return ConvertedYoloAnnotation(
        source_label_id=label.label_id,
        source_category=label.category,
        annotation=annotation,
    )


def convert_bdd100k_frame(
    frame: Bdd100kDetectionFrame,
    schema: ClassSchema,
    *,
    image_width: int,
    image_height: int,
) -> tuple[ConvertedYoloAnnotation, ...]:
    """Convert every detection label from one BDD100K frame."""
    return tuple(
        convert_bdd100k_label(
            label,
            schema,
            image_width=image_width,
            image_height=image_height,
        )
        for label in frame.labels
        if label.category
        not in schema.policy.ignored_source_categories
    )


def serialize_yolo_annotations(
    annotations: Iterable[YoloAnnotation],
    *,
    precision: int = 6,
) -> str:
    """Serialize YOLO annotations using deterministic decimal precision."""
    if (
        isinstance(precision, bool)
        or not isinstance(precision, int)
        or not 1 <= precision <= 12
    ):
        raise ValueError(
            "'precision' must be an integer between 1 and 12."
        )

    lines: list[str] = []

    for annotation in annotations:
        if (
            isinstance(annotation.class_id, bool)
            or not isinstance(annotation.class_id, int)
            or annotation.class_id < 0
        ):
            raise ValueError(
                "YOLO class identifier must be a non-negative integer."
            )

        coordinates = (
            annotation.x_center,
            annotation.y_center,
            annotation.width,
            annotation.height,
        )

        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(
                "YOLO annotation coordinates must be finite."
            )

        if not (
            0.0 <= annotation.x_center <= 1.0
            and 0.0 <= annotation.y_center <= 1.0
            and 0.0 < annotation.width <= 1.0
            and 0.0 < annotation.height <= 1.0
        ):
            raise ValueError(
                "YOLO annotation coordinates must be normalized."
            )

        lines.append(
            " ".join(
                (
                    str(annotation.class_id),
                    f"{annotation.x_center:.{precision}f}",
                    f"{annotation.y_center:.{precision}f}",
                    f"{annotation.width:.{precision}f}",
                    f"{annotation.height:.{precision}f}",
                )
            )
        )

    if not lines:
        return ""

    return "\n".join(lines) + "\n"
