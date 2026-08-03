from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

from edge_traffic_vision.data.bdd100k import (
    Bdd100kDetectionFrame,
)
from edge_traffic_vision.data.class_schema import ClassSchema


@dataclass(frozen=True, slots=True)
class Bdd100kBalancedFrameSelection:
    """Deterministic annotation-balanced BDD100K selection result."""

    frames: tuple[Bdd100kDetectionFrame, ...]
    class_annotation_counts: tuple[tuple[int, int], ...]
    source_annotation_counts: tuple[tuple[int, int], ...]
    minimum_annotations_per_class: int
    unmet_target_class_ids: tuple[int, ...]

    @property
    def frame_count(self) -> int:
        """Return the number of selected frames."""
        return len(self.frames)

    @property
    def annotation_count(self) -> int:
        """Return the selected canonical annotation count."""
        return sum(
            count
            for _, count in self.class_annotation_counts
        )

    @property
    def covered_class_ids(self) -> tuple[int, ...]:
        """Return class identifiers represented in the selection."""
        return tuple(
            class_id
            for class_id, count in self.class_annotation_counts
            if count > 0
        )

    @property
    def missing_class_ids(self) -> tuple[int, ...]:
        """Return class identifiers absent from the selection."""
        return tuple(
            class_id
            for class_id, count in self.class_annotation_counts
            if count == 0
        )

    @property
    def target_met(self) -> bool:
        """Return whether every annotation target was reached."""
        return not self.unmet_target_class_ids

    def annotation_count_for(self, class_id: int) -> int:
        """Return the selected annotation count for one class."""
        return dict(self.class_annotation_counts).get(class_id, 0)


def _positive_integer(value: int, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise ValueError(
            f"{name} must be a positive integer."
        )

    return value


def _non_negative_integer(value: int, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be a non-negative integer."
        )

    return value


def _boolean(value: bool, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean.")

    return value


def _frame_annotation_counts(
    frame: Bdd100kDetectionFrame,
    schema: ClassSchema,
) -> dict[int, int]:
    counts = {
        class_id: 0
        for class_id in schema.classes
    }

    for label in frame.labels:
        if label.category in schema.policy.ignored_source_categories:
            continue

        if label.category not in schema.source_mapping:
            raise ValueError(
                "Unknown BDD100K category "
                f"{label.category!r} in frame {frame.name!r}."
            )

        class_id = schema.source_mapping[label.category]
        counts[class_id] += 1

    return counts


def _missing_class_message(
    class_ids: set[int],
    schema: ClassSchema,
) -> str:
    details = ", ".join(
        f"{class_id}:{schema.classes[class_id]}"
        for class_id in sorted(class_ids)
    )

    return (
        "The requested selection cannot cover all canonical "
        f"classes. Missing classes: {details}"
    )


def _unmet_target_message(
    class_ids: tuple[int, ...],
    schema: ClassSchema,
    selected_counts: dict[int, int],
    source_counts: dict[int, int],
    target: int,
) -> str:
    details = ", ".join(
        (
            f"{class_id}:{schema.classes[class_id]}="
            f"{selected_counts[class_id]}/{target} "
            f"(source={source_counts[class_id]})"
        )
        for class_id in class_ids
    )

    return (
        "The requested minimum annotation target could not be met. "
        f"Unmet classes: {details}"
    )


def _update_selected_counts(
    selected_counts: dict[int, int],
    frame_counts: dict[int, int],
) -> None:
    for class_id, count in frame_counts.items():
        selected_counts[class_id] += count


def _balanced_candidate_key(
    name: str,
    *,
    focus_class_id: int,
    deficits: dict[int, int],
    counts_by_frame: dict[str, dict[int, int]],
    source_counts: dict[int, int],
    required_class_ids: tuple[int, ...],
    balance_priority: dict[str, float],
) -> tuple[float, int, int, float, str, str]:
    counts = counts_by_frame[name]
    focus_gain = min(
        counts[focus_class_id],
        deficits[focus_class_id],
    )
    weighted_gain = sum(
        (
            min(counts[class_id], deficits[class_id])
            / source_counts[class_id]
        )
        for class_id in required_class_ids
        if (
            deficits[class_id] > 0
            and source_counts[class_id] > 0
        )
    )
    deficit_classes_covered = sum(
        1
        for class_id in required_class_ids
        if (
            deficits[class_id] > 0
            and counts[class_id] > 0
        )
    )

    return (
        -weighted_gain,
        -focus_gain,
        -deficit_classes_covered,
        balance_priority[name],
        name.casefold(),
        name,
    )


def select_bdd100k_frames_balanced(
    frames: Iterable[Bdd100kDetectionFrame],
    schema: ClassSchema,
    *,
    limit: int,
    random_seed: int,
    minimum_annotations_per_class: int,
    require_all_classes: bool = True,
    require_minimum_annotations: bool = False,
) -> Bdd100kBalancedFrameSelection:
    """Select frames using coverage, rare-class targets, and random fill."""
    requested_limit = _positive_integer(limit, "limit")
    seed = _non_negative_integer(random_seed, "random_seed")
    target = _positive_integer(
        minimum_annotations_per_class,
        "minimum_annotations_per_class",
    )
    require_coverage = _boolean(
        require_all_classes,
        "require_all_classes",
    )
    require_targets = _boolean(
        require_minimum_annotations,
        "require_minimum_annotations",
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
            "Balanced BDD100K selection requires at least one frame."
        )

    frame_names = tuple(
        frame.name
        for frame in ordered_frames
    )

    if len(set(frame_names)) != len(frame_names):
        raise ValueError(
            "BDD100K frame names must be unique for selection."
        )

    effective_limit = min(requested_limit, len(ordered_frames))
    required_class_ids = tuple(sorted(schema.classes))
    frame_by_name = {
        frame.name: frame
        for frame in ordered_frames
    }
    counts_by_frame = {
        frame.name: _frame_annotation_counts(frame, schema)
        for frame in ordered_frames
    }

    source_counts = {
        class_id: sum(
            counts[class_id]
            for counts in counts_by_frame.values()
        )
        for class_id in required_class_ids
    }
    selected_counts = {
        class_id: 0
        for class_id in required_class_ids
    }
    candidates_by_class = {
        class_id: tuple(
            frame.name
            for frame in ordered_frames
            if counts_by_frame[frame.name][class_id] > 0
        )
        for class_id in required_class_ids
    }

    coverage_random = random.Random(seed)
    coverage_priority = {
        frame.name: coverage_random.random()
        for frame in ordered_frames
    }
    balance_random = random.Random(seed + 1)
    balance_priority = {
        frame.name: balance_random.random()
        for frame in ordered_frames
    }

    selected_names: set[str] = set()
    selected_frames: list[Bdd100kDetectionFrame] = []

    if require_coverage:
        uncovered = set(required_class_ids)

        while uncovered and len(selected_frames) < effective_limit:
            candidates = [
                frame
                for frame in ordered_frames
                if (
                    frame.name not in selected_names
                    and {
                        class_id
                        for class_id, count in (
                            counts_by_frame[frame.name].items()
                        )
                        if count > 0
                    }
                    & uncovered
                )
            ]

            if not candidates:
                break

            selected_frame = min(
                candidates,
                key=lambda frame: (
                    -len(
                        {
                            class_id
                            for class_id, count in (
                                counts_by_frame[frame.name].items()
                            )
                            if count > 0
                        }
                        & uncovered
                    ),
                    coverage_priority[frame.name],
                    frame.name.casefold(),
                    frame.name,
                ),
            )

            selected_frames.append(selected_frame)
            selected_names.add(selected_frame.name)
            frame_counts = counts_by_frame[selected_frame.name]
            _update_selected_counts(selected_counts, frame_counts)
            uncovered.difference_update(
                class_id
                for class_id, count in frame_counts.items()
                if count > 0
            )

        if uncovered:
            raise ValueError(
                _missing_class_message(uncovered, schema)
            )

    while len(selected_frames) < effective_limit:
        deficits = {
            class_id: max(
                target - selected_counts[class_id],
                0,
            )
            for class_id in required_class_ids
        }
        eligible_class_ids = [
            class_id
            for class_id in required_class_ids
            if (
                deficits[class_id] > 0
                and any(
                    name not in selected_names
                    for name in candidates_by_class[class_id]
                )
            )
        ]

        if not eligible_class_ids:
            break

        focus_class_id = min(
            eligible_class_ids,
            key=lambda class_id: (
                source_counts[class_id],
                -deficits[class_id],
                class_id,
            ),
        )
        candidate_names = [
            name
            for name in candidates_by_class[focus_class_id]
            if name not in selected_names
        ]

        candidate_key = partial(
            _balanced_candidate_key,
            focus_class_id=focus_class_id,
            deficits=deficits,
            counts_by_frame=counts_by_frame,
            source_counts=source_counts,
            required_class_ids=required_class_ids,
            balance_priority=balance_priority,
        )
        selected_name = min(
            candidate_names,
            key=candidate_key,
        )
        selected_frame = frame_by_name[selected_name]
        selected_frames.append(selected_frame)
        selected_names.add(selected_name)
        _update_selected_counts(
            selected_counts,
            counts_by_frame[selected_name],
        )

    remaining_frames = [
        frame
        for frame in ordered_frames
        if frame.name not in selected_names
    ]
    fill_random = random.Random(seed + 2)
    fill_random.shuffle(remaining_frames)
    remaining_capacity = effective_limit - len(selected_frames)

    for frame in remaining_frames[:remaining_capacity]:
        selected_frames.append(frame)
        selected_names.add(frame.name)
        _update_selected_counts(
            selected_counts,
            counts_by_frame[frame.name],
        )

    unmet_target_class_ids = tuple(
        class_id
        for class_id in required_class_ids
        if selected_counts[class_id] < target
    )

    if require_targets and unmet_target_class_ids:
        raise ValueError(
            _unmet_target_message(
                unmet_target_class_ids,
                schema,
                selected_counts,
                source_counts,
                target,
            )
        )

    return Bdd100kBalancedFrameSelection(
        frames=tuple(selected_frames),
        class_annotation_counts=tuple(
            (class_id, selected_counts[class_id])
            for class_id in required_class_ids
        ),
        source_annotation_counts=tuple(
            (class_id, source_counts[class_id])
            for class_id in required_class_ids
        ),
        minimum_annotations_per_class=target,
        unmet_target_class_ids=unmet_target_class_ids,
    )
