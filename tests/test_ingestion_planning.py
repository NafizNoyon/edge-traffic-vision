from __future__ import annotations

from pathlib import Path

import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.ingestion_planning import (
    plan_bdd100k_frame,
    plan_bdd100k_frames,
)


def _frame(
    name: str,
    *,
    annotation_count: int = 0,
) -> Bdd100kDetectionFrame:
    """Create one frame with a requested annotation count."""
    labels = tuple(
        Bdd100kDetectionLabel(
            label_id=f"label-{index}",
            category="car",
            box=Bdd100kBoundingBox(
                x1=0.0,
                y1=0.0,
                x2=10.0,
                y2=10.0,
            ),
            attributes={},
        )
        for index in range(annotation_count)
    )

    return Bdd100kDetectionFrame(
        name=name,
        attributes={},
        labels=labels,
    )


def test_plan_frame_builds_expected_train_paths(
    tmp_path: Path,
) -> None:
    raw_images = tmp_path / "raw" / "train"
    images_root = tmp_path / "interim" / "images"
    labels_root = tmp_path / "interim" / "labels"

    plan = plan_bdd100k_frame(
        _frame(
            "sample.jpg",
            annotation_count=2,
        ),
        split="train",
        source_images_directory=raw_images,
        images_root=images_root,
        labels_root=labels_root,
    )

    assert plan.split == "train"
    assert plan.frame.name == "sample.jpg"
    assert plan.annotation_count == 2

    assert plan.source_image_path == (
        raw_images / "sample.jpg"
    )
    assert plan.destination_image_path == (
        images_root / "train" / "sample.jpg"
    )
    assert plan.destination_label_path == (
        labels_root / "train" / "sample.txt"
    )


def test_plan_frame_builds_expected_validation_paths(
    tmp_path: Path,
) -> None:
    plan = plan_bdd100k_frame(
        _frame("sample.png"),
        split="val",
        source_images_directory=tmp_path / "raw",
        images_root=tmp_path / "images",
        labels_root=tmp_path / "labels",
    )

    assert plan.split == "val"
    assert plan.destination_image_path == (
        tmp_path / "images" / "val" / "sample.png"
    )
    assert plan.destination_label_path == (
        tmp_path / "labels" / "val" / "sample.txt"
    )


def test_plan_frames_preserves_input_order(
    tmp_path: Path,
) -> None:
    plans = plan_bdd100k_frames(
        (
            _frame("03.jpg"),
            _frame("01.jpg"),
            _frame("02.jpg"),
        ),
        split="train",
        source_images_directory=tmp_path / "raw",
        images_root=tmp_path / "images",
        labels_root=tmp_path / "labels",
    )

    assert tuple(
        plan.frame.name
        for plan in plans
    ) == (
        "03.jpg",
        "01.jpg",
        "02.jpg",
    )


def test_plan_frames_accepts_generator_input(
    tmp_path: Path,
) -> None:
    frames = (
        _frame(name)
        for name in (
            "01.jpg",
            "02.jpg",
        )
    )

    plans = plan_bdd100k_frames(
        frames,
        split="train",
        source_images_directory=tmp_path / "raw",
        images_root=tmp_path / "images",
        labels_root=tmp_path / "labels",
    )

    assert len(plans) == 2


def test_plan_frames_accepts_empty_collection(
    tmp_path: Path,
) -> None:
    plans = plan_bdd100k_frames(
        (),
        split="train",
        source_images_directory=tmp_path / "raw",
        images_root=tmp_path / "images",
        labels_root=tmp_path / "labels",
    )

    assert plans == ()


def test_case_insensitive_image_collision_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate destination image path",
    ):
        plan_bdd100k_frames(
            (
                _frame("Sample.jpg"),
                _frame("sample.JPG"),
            ),
            split="train",
            source_images_directory=tmp_path / "raw",
            images_root=tmp_path / "images",
            labels_root=tmp_path / "labels",
        )


def test_different_image_extensions_with_same_stem_are_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate destination label path",
    ):
        plan_bdd100k_frames(
            (
                _frame("sample.jpg"),
                _frame("sample.png"),
            ),
            split="val",
            source_images_directory=tmp_path / "raw",
            images_root=tmp_path / "images",
            labels_root=tmp_path / "labels",
        )


@pytest.mark.parametrize(
    "invalid_split",
    [
        "",
        "test",
    ],
)
def test_invalid_split_is_rejected(
    tmp_path: Path,
    invalid_split: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="'split'|Unsupported dataset split",
    ):
        plan_bdd100k_frame(
            _frame("sample.jpg"),
            split=invalid_split,
            source_images_directory=tmp_path / "raw",
            images_root=tmp_path / "images",
            labels_root=tmp_path / "labels",
        )


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        ".",
        "..",
        "nested/sample.jpg",
        r"nested\sample.jpg",
        "sample",
    ],
)
def test_invalid_frame_name_is_rejected(
    tmp_path: Path,
    invalid_name: str,
) -> None:
    with pytest.raises(ValueError):
        plan_bdd100k_frame(
            _frame(invalid_name),
            split="train",
            source_images_directory=tmp_path / "raw",
            images_root=tmp_path / "images",
            labels_root=tmp_path / "labels",
        )


def test_same_source_and_destination_image_is_rejected(
    tmp_path: Path,
) -> None:
    images_root = tmp_path / "images"

    with pytest.raises(
        ValueError,
        match="must be different",
    ):
        plan_bdd100k_frame(
            _frame("sample.jpg"),
            split="train",
            source_images_directory=(
                images_root / "train"
            ),
            images_root=images_root,
            labels_root=tmp_path / "labels",
        )
