from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from edge_traffic_vision.data.bdd100k import (
    Bdd100kDetectionFrame,
)
from edge_traffic_vision.data.class_schema import ClassSchema


@dataclass(frozen=True, slots=True)
class Bdd100kFrameSelection:
    """Deterministic selection result for BDD100K frames."""

    frames: tuple[Bdd100kDetectionFrame, ...]
    covered_class_ids: tuple[int, ...]
    missing_class_ids: tuple[int, ...]

    @property
    def frame_count(self) -> int:
        """Return the number of selected frames."""
        return len(self.frames)

    @property
    def annotation_count(self) -> int:
        """Return the number of annotations in selected frames."""
        return sum(
            len(frame.labels)
            for frame in self.frames
        )


def _positive_integer(
    value: int,
    name: str,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise ValueError(
            f"'{name}' must be a positive integer."
        )

    return value


def _non_negative_integer(
    value: int,
    name: str,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise ValueError(
            f"'{name}' must be a non-negative integer."
        )

    return value


def _frame_class_ids(
    frame: Bdd100kDetectionFrame,
    schema: ClassSchema,
) -> frozenset[int]:
    class_ids: set[int] = set()

    for label in frame.labels:
        if label.category in schema.policy.ignored_source_categories:
            continue

        if label.category not in schema.source_mapping:
            raise ValueError(
                "Unknown BDD100K category "
                f"'{label.category}' in frame '{frame.name}'."
            )

        class_ids.add(
            schema.source_mapping[label.category]
        )

    return frozenset(class_ids)


def _missing_class_message(
    missing_class_ids: set[int],
    schema: ClassSchema,
) -> str:
    missing_classes = ", ".join(
        f"{class_id}:{schema.classes[class_id]}"
        for class_id in sorted(missing_class_ids)
    )

    return (
        "The requested selection cannot cover all canonical "
        f"classes. Missing classes: {missing_classes}"
    )


def select_bdd100k_frames(
    frames: Iterable[Bdd100kDetectionFrame],
    schema: ClassSchema,
    *,
    limit: int,
    random_seed: int,
    require_all_classes: bool = True,
) -> Bdd100kFrameSelection:
    """Select frames using class coverage followed by seeded random fill."""
    requested_limit = _positive_integer(
        limit,
        "limit",
    )
    seed = _non_negative_integer(
        random_seed,
        "random_seed",
    )

    if not isinstance(require_all_classes, bool):
        raise TypeError(
            "'require_all_classes' must be a boolean."
        )

    ordered_frames = tuple(
        sorted(
            frames,
            key=lambda frame: (
                frame.name.casefold(),
                frame.name,
            ),
        )
    )

    if not ordered_frames:
        raise ValueError(
            "BDD100K frame selection requires at least one frame."
        )

    effective_limit = min(
        requested_limit,
        len(ordered_frames),
    )

    frame_classes = {
        frame.name: _frame_class_ids(
            frame,
            schema,
        )
        for frame in ordered_frames
    }

    required_class_ids = set(
        schema.classes
    )
    uncovered_class_ids = set(
        required_class_ids
    )

    coverage_random = random.Random(seed)
    coverage_priority = {
        frame.name: coverage_random.random()
        for frame in ordered_frames
    }

    selected_frames: list[Bdd100kDetectionFrame] = []
    selected_names: set[str] = set()

    while (
        uncovered_class_ids
        and len(selected_frames) < effective_limit
    ):
        candidates = [
            frame
            for frame in ordered_frames
            if (
                frame.name not in selected_names
                and frame_classes[frame.name]
                & uncovered_class_ids
            )
        ]

        if not candidates:
            break

        selected_frame = min(
            candidates,
            key=lambda frame: (
                -len(
                    frame_classes[frame.name]
                    & uncovered_class_ids
                ),
                coverage_priority[frame.name],
                frame.name.casefold(),
                frame.name,
            ),
        )

        selected_frames.append(
            selected_frame
        )
        selected_names.add(
            selected_frame.name
        )
        uncovered_class_ids.difference_update(
            frame_classes[selected_frame.name]
        )

    if require_all_classes and uncovered_class_ids:
        raise ValueError(
            _missing_class_message(
                uncovered_class_ids,
                schema,
            )
        )

    remaining_frames = [
        frame
        for frame in ordered_frames
        if frame.name not in selected_names
    ]

    fill_random = random.Random(seed + 1)
    fill_random.shuffle(
        remaining_frames
    )

    remaining_capacity = (
        effective_limit - len(selected_frames)
    )

    selected_frames.extend(
        remaining_frames[:remaining_capacity]
    )

    covered_class_ids: set[int] = set()

    for frame in selected_frames:
        covered_class_ids.update(
            frame_classes[frame.name]
        )

    missing_class_ids = (
        required_class_ids - covered_class_ids
    )

    return Bdd100kFrameSelection(
        frames=tuple(selected_frames),
        covered_class_ids=tuple(
            sorted(covered_class_ids)
        ),
        missing_class_ids=tuple(
            sorted(missing_class_ids)
        ),
    )
