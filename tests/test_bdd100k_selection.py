from __future__ import annotations

from collections.abc import Iterable

import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.bdd100k_selection import (
    select_bdd100k_frames,
)
from edge_traffic_vision.data.class_schema import (
    ClassSchema,
    ClassSchemaPolicy,
)


def _schema() -> ClassSchema:
    """Create a compact canonical schema for selector testing."""
    return ClassSchema(
        version=1,
        dataset="bdd100k",
        class_count=3,
        classes={
            0: "person",
            1: "car",
            2: "bus",
        },
        source_mapping={
            "person": 0,
            "car": 1,
            "bus": 2,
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
    """Create one detection frame with requested categories."""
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
    """Return frame names from a selection result."""
    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=5,
        random_seed=42,
        require_all_classes=True,
    )

    return tuple(
        frame.name
        for frame in result.frames
    )


def test_selection_is_independent_of_input_order() -> None:
    frames = (
        _frame("05.jpg", "person"),
        _frame("01.jpg", "person", "car"),
        _frame("04.jpg", "bus"),
        _frame("03.jpg", "car"),
        _frame("02.jpg", "bus"),
    )

    assert _selected_names(frames) == _selected_names(
        reversed(frames)
    )


def test_selection_prioritizes_maximum_class_coverage() -> None:
    frames = (
        _frame("person.jpg", "person"),
        _frame("multi.jpg", "person", "car"),
        _frame("bus.jpg", "bus"),
        _frame("car.jpg", "car"),
    )

    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=2,
        random_seed=42,
        require_all_classes=True,
    )

    assert tuple(
        frame.name
        for frame in result.frames
    ) == (
        "multi.jpg",
        "bus.jpg",
    )
    assert result.covered_class_ids == (0, 1, 2)
    assert result.missing_class_ids == ()


def test_selection_fills_remaining_capacity() -> None:
    frames = (
        _frame("multi.jpg", "person", "car"),
        _frame("bus.jpg", "bus"),
        _frame("extra-person.jpg", "person"),
        _frame("extra-car.jpg", "car"),
        _frame("extra-bus.jpg", "bus"),
    )

    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=4,
        random_seed=42,
        require_all_classes=True,
    )

    assert result.frame_count == 4
    assert result.annotation_count == 5
    assert result.covered_class_ids == (0, 1, 2)
    assert result.missing_class_ids == ()


def test_limit_larger_than_dataset_selects_all_frames() -> None:
    frames = (
        _frame("person.jpg", "person"),
        _frame("car.jpg", "car"),
        _frame("bus.jpg", "bus"),
    )

    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=100,
        random_seed=42,
        require_all_classes=True,
    )

    assert result.frame_count == 3
    assert {
        frame.name
        for frame in result.frames
    } == {
        "person.jpg",
        "car.jpg",
        "bus.jpg",
    }


def test_incomplete_coverage_is_reported_when_allowed() -> None:
    result = select_bdd100k_frames(
        [_frame("person.jpg", "person")],
        _schema(),
        limit=1,
        random_seed=42,
        require_all_classes=False,
    )

    assert result.covered_class_ids == (0,)
    assert result.missing_class_ids == (1, 2)


def test_missing_required_classes_raise_error() -> None:
    with pytest.raises(
        ValueError,
        match=r"Missing classes: 1:car, 2:bus",
    ):
        select_bdd100k_frames(
            [_frame("person.jpg", "person")],
            _schema(),
            limit=1,
            random_seed=42,
            require_all_classes=True,
        )


def test_unknown_source_category_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Unknown BDD100K category "
            "'unknown' in frame 'sample.jpg'"
        ),
    ):
        select_bdd100k_frames(
            [_frame("sample.jpg", "unknown")],
            _schema(),
            limit=1,
            random_seed=42,
            require_all_classes=False,
        )


def test_empty_frame_collection_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="requires at least one frame",
    ):
        select_bdd100k_frames(
            (),
            _schema(),
            limit=1,
            random_seed=42,
            require_all_classes=False,
        )


@pytest.mark.parametrize(
    "invalid_limit",
    [
        0,
        -1,
        True,
    ],
)
def test_invalid_limit_is_rejected(
    invalid_limit: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="'limit' must be a positive integer",
    ):
        select_bdd100k_frames(
            [_frame("sample.jpg", "person")],
            _schema(),
            limit=invalid_limit,
            random_seed=42,
            require_all_classes=False,
        )


@pytest.mark.parametrize(
    "invalid_seed",
    [
        -1,
        True,
    ],
)
def test_invalid_random_seed_is_rejected(
    invalid_seed: int,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "'random_seed' must be a non-negative integer"
        ),
    ):
        select_bdd100k_frames(
            [_frame("sample.jpg", "person")],
            _schema(),
            limit=1,
            random_seed=invalid_seed,
            require_all_classes=False,
        )


def test_require_all_classes_must_be_boolean() -> None:
    with pytest.raises(
        TypeError,
        match="'require_all_classes' must be a boolean",
    ):
        select_bdd100k_frames(
            [_frame("sample.jpg", "person")],
            _schema(),
            limit=1,
            random_seed=42,
            require_all_classes="yes",  # type: ignore[arg-type]
        )


def test_annotation_count_includes_all_selected_labels() -> None:
    frames = (
        _frame("multi.jpg", "person", "car"),
        _frame("bus.jpg", "bus"),
    )

    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=2,
        random_seed=42,
        require_all_classes=True,
    )

    assert result.annotation_count == 3


def test_selection_accepts_generator_input() -> None:
    source_frames = (
        _frame("person.jpg", "person"),
        _frame("car.jpg", "car"),
        _frame("bus.jpg", "bus"),
    )

    frame_generator = (
        frame
        for frame in source_frames
    )

    result = select_bdd100k_frames(
        frame_generator,
        _schema(),
        limit=3,
        random_seed=42,
        require_all_classes=True,
    )

    assert result.frame_count == 3
    assert result.covered_class_ids == (0, 1, 2)

def test_ignored_source_category_does_not_affect_coverage() -> None:
    frames = (
        _frame("person.jpg", "person", "trailer"),
        _frame("car.jpg", "car"),
        _frame("bus.jpg", "bus"),
    )

    result = select_bdd100k_frames(
        frames,
        _schema(),
        limit=3,
        random_seed=42,
        require_all_classes=True,
    )

    assert result.covered_class_ids == (0, 1, 2)
    assert result.missing_class_ids == ()
