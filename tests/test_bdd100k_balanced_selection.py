from __future__ import annotations

from collections.abc import Iterable

import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.bdd100k_balanced_selection import (
    select_bdd100k_frames_balanced,
)
from edge_traffic_vision.data.class_schema import (
    ClassSchema,
    ClassSchemaPolicy,
)


def _schema() -> ClassSchema:
    """Create a compact schema for balanced-selector tests."""
    return ClassSchema(
        version=1,
        dataset="bdd100k",
        class_count=3,
        classes={
            0: "person",
            1: "car",
            2: "train",
        },
        source_mapping={
            "person": 0,
            "car": 1,
            "train": 2,
        },
        policy=ClassSchemaPolicy(
            preserve_native_categories=True,
            unknown_category="error",
            ignored_source_categories=("trailer",),
        ),
    )


def _frame(
    name: str,
    *categories: str,
) -> Bdd100kDetectionFrame:
    """Create one synthetic BDD100K detection frame."""
    labels = tuple(
        Bdd100kDetectionLabel(
            label_id=f"{name}-{index}",
            category=category,
            box=Bdd100kBoundingBox(
                x1=0.0,
                y1=0.0,
                x2=10.0,
                y2=10.0,
            ),
            attributes={},
        )
        for index, category in enumerate(categories)
    )

    return Bdd100kDetectionFrame(
        name=name,
        attributes={},
        labels=labels,
    )


def _selected_names(
    frames: Iterable[Bdd100kDetectionFrame],
) -> tuple[str, ...]:
    result = select_bdd100k_frames_balanced(
        frames,
        _schema(),
        limit=4,
        random_seed=42,
        minimum_annotations_per_class=2,
        require_all_classes=True,
        require_minimum_annotations=False,
    )

    return tuple(frame.name for frame in result.frames)


def test_balanced_selection_is_input_order_independent() -> None:
    frames = (
        _frame("04.jpg", "person"),
        _frame("01.jpg", "person", "car"),
        _frame("03.jpg", "train"),
        _frame("02.jpg", "train", "car"),
        _frame("05.jpg", "person", "person"),
    )

    assert _selected_names(frames) == _selected_names(
        reversed(frames)
    )


def test_balanced_selection_prioritizes_rare_target() -> None:
    frames = (
        _frame("multi.jpg", "person", "car", "train"),
        _frame("rare-second.jpg", "train"),
        _frame("common-a.jpg", "person", "person", "car"),
        _frame("common-b.jpg", "person", "car", "car"),
    )

    result = select_bdd100k_frames_balanced(
        frames,
        _schema(),
        limit=2,
        random_seed=42,
        minimum_annotations_per_class=2,
        require_all_classes=True,
        require_minimum_annotations=False,
    )

    assert tuple(frame.name for frame in result.frames) == (
        "multi.jpg",
        "rare-second.jpg",
    )
    assert result.annotation_count_for(2) == 2
    assert 2 not in result.unmet_target_class_ids


def test_unreachable_target_is_reported_when_allowed() -> None:
    result = select_bdd100k_frames_balanced(
        [
            _frame("multi.jpg", "person", "car", "train"),
        ],
        _schema(),
        limit=1,
        random_seed=42,
        minimum_annotations_per_class=2,
        require_all_classes=True,
        require_minimum_annotations=False,
    )

    assert result.target_met is False
    assert result.unmet_target_class_ids == (0, 1, 2)
    assert result.class_annotation_counts == (
        (0, 1),
        (1, 1),
        (2, 1),
    )


def test_unreachable_required_target_raises_error() -> None:
    with pytest.raises(
        ValueError,
        match="minimum annotation target could not be met",
    ):
        select_bdd100k_frames_balanced(
            [
                _frame("multi.jpg", "person", "car", "train"),
            ],
            _schema(),
            limit=1,
            random_seed=42,
            minimum_annotations_per_class=2,
            require_all_classes=True,
            require_minimum_annotations=True,
        )


def test_missing_required_class_raises_error() -> None:
    with pytest.raises(
        ValueError,
        match=r"Missing classes: 2:train",
    ):
        select_bdd100k_frames_balanced(
            [
                _frame("person.jpg", "person"),
                _frame("car.jpg", "car"),
            ],
            _schema(),
            limit=2,
            random_seed=42,
            minimum_annotations_per_class=1,
            require_all_classes=True,
        )


def test_balanced_selection_fills_remaining_capacity() -> None:
    frames = (
        _frame("multi.jpg", "person", "car", "train"),
        _frame("extra-a.jpg", "person"),
        _frame("extra-b.jpg", "car"),
        _frame("extra-c.jpg", "train"),
    )

    result = select_bdd100k_frames_balanced(
        frames,
        _schema(),
        limit=3,
        random_seed=42,
        minimum_annotations_per_class=1,
        require_all_classes=True,
    )

    assert result.frame_count == 3
    assert result.covered_class_ids == (0, 1, 2)
    assert result.missing_class_ids == ()


def test_ignored_category_does_not_affect_counts() -> None:
    result = select_bdd100k_frames_balanced(
        [
            _frame(
                "multi.jpg",
                "person",
                "car",
                "train",
                "trailer",
            ),
        ],
        _schema(),
        limit=1,
        random_seed=42,
        minimum_annotations_per_class=1,
        require_all_classes=True,
    )

    assert result.annotation_count == 3
    assert result.class_annotation_counts == (
        (0, 1),
        (1, 1),
        (2, 1),
    )


@pytest.mark.parametrize(
    "invalid_target",
    [0, -1, True],
)
def test_invalid_annotation_target_is_rejected(
    invalid_target: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="minimum_annotations_per_class must be a positive integer",
    ):
        select_bdd100k_frames_balanced(
            [_frame("multi.jpg", "person", "car", "train")],
            _schema(),
            limit=1,
            random_seed=42,
            minimum_annotations_per_class=invalid_target,
            require_all_classes=True,
        )


def test_duplicate_frame_names_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="frame names must be unique",
    ):
        select_bdd100k_frames_balanced(
            [
                _frame("same.jpg", "person", "car"),
                _frame("same.jpg", "train"),
            ],
            _schema(),
            limit=2,
            random_seed=42,
            minimum_annotations_per_class=1,
            require_all_classes=True,
        )
