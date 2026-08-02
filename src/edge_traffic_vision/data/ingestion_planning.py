from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from edge_traffic_vision.data.bdd100k import (
    Bdd100kDetectionFrame,
)

_SUPPORTED_SPLITS = frozenset(
    {
        "train",
        "val",
    }
)


@dataclass(frozen=True, slots=True)
class Bdd100kFrameIngestionPlan:
    """Filesystem plan for ingesting one BDD100K frame."""

    split: str
    frame: Bdd100kDetectionFrame
    source_image_path: Path
    destination_image_path: Path
    destination_label_path: Path

    @property
    def annotation_count(self) -> int:
        """Return the number of source annotations."""
        return len(self.frame.labels)


def _validated_split(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            "'split' must be a non-empty string."
        )

    if value not in _SUPPORTED_SPLITS:
        supported = ", ".join(
            sorted(_SUPPORTED_SPLITS)
        )

        raise ValueError(
            f"Unsupported dataset split '{value}'. "
            f"Supported values: {supported}"
        )

    return value


def _validated_image_filename(
    value: str,
) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            "BDD100K frame name must be a non-empty string."
        )

    if (
        value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(
            "BDD100K frame name must contain only "
            "an image filename."
        )

    image_name = Path(value)

    if not image_name.suffix:
        raise ValueError(
            "BDD100K frame name must include "
            "an image extension."
        )

    return value


def plan_bdd100k_frame(
    frame: Bdd100kDetectionFrame,
    *,
    split: str,
    source_images_directory: str | Path,
    images_root: str | Path,
    labels_root: str | Path,
) -> Bdd100kFrameIngestionPlan:
    """Build source and destination paths for one frame."""
    split_name = _validated_split(split)
    frame_name = _validated_image_filename(
        frame.name
    )

    source_image_path = (
        Path(source_images_directory)
        / frame_name
    )

    destination_image_path = (
        Path(images_root)
        / split_name
        / frame_name
    )

    destination_label_path = (
        Path(labels_root)
        / split_name
        / Path(frame_name).with_suffix(".txt").name
    )

    if (
        source_image_path.resolve()
        == destination_image_path.resolve()
    ):
        raise ValueError(
            "Source and destination image paths "
            "must be different."
        )

    return Bdd100kFrameIngestionPlan(
        split=split_name,
        frame=frame,
        source_image_path=source_image_path,
        destination_image_path=destination_image_path,
        destination_label_path=destination_label_path,
    )


def plan_bdd100k_frames(
    frames: Iterable[Bdd100kDetectionFrame],
    *,
    split: str,
    source_images_directory: str | Path,
    images_root: str | Path,
    labels_root: str | Path,
) -> tuple[Bdd100kFrameIngestionPlan, ...]:
    """Build plans and reject case-insensitive path collisions."""
    plans = tuple(
        plan_bdd100k_frame(
            frame,
            split=split,
            source_images_directory=(
                source_images_directory
            ),
            images_root=images_root,
            labels_root=labels_root,
        )
        for frame in frames
    )

    image_destinations: dict[str, str] = {}
    label_destinations: dict[str, str] = {}

    for plan in plans:
        image_key = (
            plan.destination_image_path
            .as_posix()
            .casefold()
        )
        label_key = (
            plan.destination_label_path
            .as_posix()
            .casefold()
        )

        previous_image = image_destinations.get(
            image_key
        )

        if previous_image is not None:
            raise ValueError(
                "Duplicate destination image path for "
                f"'{previous_image}' and "
                f"'{plan.frame.name}'."
            )

        previous_label = label_destinations.get(
            label_key
        )

        if previous_label is not None:
            raise ValueError(
                "Duplicate destination label path for "
                f"'{previous_label}' and "
                f"'{plan.frame.name}'."
            )

        image_destinations[image_key] = (
            plan.frame.name
        )
        label_destinations[label_key] = (
            plan.frame.name
        )

    return plans
