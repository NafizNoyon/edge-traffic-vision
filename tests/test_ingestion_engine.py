from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.class_schema import (
    ClassSchema,
    ClassSchemaPolicy,
)
from edge_traffic_vision.data.ingestion_engine import (
    execute_bdd100k_dataset,
    preflight_bdd100k_destinations,
    prepare_bdd100k_dataset,
    prepare_bdd100k_frame,
    prepare_bdd100k_split,
)
from edge_traffic_vision.data.ingestion_planning import (
    Bdd100kFrameIngestionPlan,
    plan_bdd100k_frame,
)


def _schema() -> ClassSchema:
    """Create a compact class schema for ingestion testing."""
    return ClassSchema(
        version=1,
        dataset="bdd100k",
        class_count=2,
        classes={
            0: "person",
            1: "car",
        },
        source_mapping={
            "person": 0,
            "car": 1,
        },
        policy=ClassSchemaPolicy(
            preserve_native_categories=True,
            unknown_category="error",
        ),
    )


def _write_image(
    path: Path,
    *,
    width: int = 200,
    height: int = 100,
    channels: int = 3,
) -> None:
    """Write a synthetic image for ingestion tests."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shape = (
        (height, width)
        if channels == 1
        else (height, width, channels)
    )

    image = np.zeros(
        shape,
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        path.suffix,
        image,
    )

    if not success:
        raise RuntimeError(
            f"Failed to encode test image: {path}"
        )

    encoded.tofile(str(path))


def _label(
    *,
    category: str = "car",
    label_id: str | None = "label-1",
    box: Bdd100kBoundingBox | None = None,
) -> Bdd100kDetectionLabel:
    """Create one BDD100K label for ingestion tests."""
    return Bdd100kDetectionLabel(
        label_id=label_id,
        category=category,
        box=box
        or Bdd100kBoundingBox(
            x1=20.0,
            y1=10.0,
            x2=100.0,
            y2=50.0,
        ),
        attributes={},
    )


def _plan(
    tmp_path: Path,
    frame: Bdd100kDetectionFrame,
) -> Bdd100kFrameIngestionPlan:
    """Create an ingestion plan for one frame."""
    return plan_bdd100k_frame(
        frame,
        split="train",
        source_images_directory=tmp_path / "raw",
        images_root=tmp_path / "interim" / "images",
        labels_root=tmp_path / "interim" / "labels",
    )


def test_prepare_frame_returns_expected_conversion(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="sample.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    prepared = prepare_bdd100k_frame(
        plan,
        _schema(),
    )

    assert prepared.plan == plan
    assert prepared.width == 200
    assert prepared.height == 100
    assert prepared.channels == 3
    assert prepared.annotation_count == 1
    assert prepared.class_ids == (1,)
    assert prepared.source_categories == ("car",)

    assert prepared.annotations[0].class_id == 1
    assert prepared.annotations[0].x_center == pytest.approx(0.3)
    assert prepared.annotations[0].y_center == pytest.approx(0.3)
    assert prepared.annotations[0].width == pytest.approx(0.4)
    assert prepared.annotations[0].height == pytest.approx(0.4)

    assert prepared.label_content == (
        "1 0.300000 0.300000 0.400000 0.400000\n"
    )


def test_prepare_empty_frame_returns_empty_label_content(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="empty.png",
        attributes={},
        labels=(),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    prepared = prepare_bdd100k_frame(
        plan,
        _schema(),
    )

    assert prepared.annotation_count == 0
    assert prepared.annotations == ()
    assert prepared.class_ids == ()
    assert prepared.source_categories == ()
    assert prepared.label_content == ""


def test_prepare_frame_preserves_annotation_order(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="ordered.jpg",
        attributes={},
        labels=(
            _label(
                category="car",
                label_id="car-1",
            ),
            _label(
                category="person",
                label_id="person-1",
                box=Bdd100kBoundingBox(
                    x1=100.0,
                    y1=50.0,
                    x2=180.0,
                    y2=90.0,
                ),
            ),
            _label(
                category="car",
                label_id="car-2",
                box=Bdd100kBoundingBox(
                    x1=0.0,
                    y1=0.0,
                    x2=20.0,
                    y2=20.0,
                ),
            ),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    prepared = prepare_bdd100k_frame(
        plan,
        _schema(),
    )

    assert prepared.source_categories == (
        "car",
        "person",
        "car",
    )
    assert tuple(
        item.source_label_id
        for item in prepared.converted_annotations
    ) == (
        "car-1",
        "person-1",
        "car-2",
    )
    assert tuple(
        annotation.class_id
        for annotation in prepared.annotations
    ) == (
        1,
        0,
        1,
    )
    assert prepared.class_ids == (0, 1)


def test_prepare_frame_supports_grayscale_image(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="grayscale.png",
        attributes={},
        labels=(),
    )
    plan = _plan(tmp_path, frame)

    _write_image(
        plan.source_image_path,
        width=80,
        height=60,
        channels=1,
    )

    prepared = prepare_bdd100k_frame(
        plan,
        _schema(),
    )

    assert prepared.width == 80
    assert prepared.height == 60
    assert prepared.channels == 1


def test_prepare_frame_uses_requested_precision(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="precision.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    prepared = prepare_bdd100k_frame(
        plan,
        _schema(),
        precision=3,
    )

    assert prepared.label_content == (
        "1 0.300 0.300 0.400 0.400\n"
    )


def test_prepare_frame_does_not_write_destinations(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="readonly.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    prepare_bdd100k_frame(
        plan,
        _schema(),
    )

    assert not plan.destination_image_path.exists()
    assert not plan.destination_label_path.exists()


def test_prepare_frame_rejects_missing_source_image(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="missing.jpg",
        attributes={},
        labels=(),
    )
    plan = _plan(tmp_path, frame)

    with pytest.raises(
        FileNotFoundError,
        match="Dataset image not found",
    ):
        prepare_bdd100k_frame(
            plan,
            _schema(),
        )


def test_prepare_frame_rejects_corrupted_source_image(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="corrupted.jpg",
        attributes={},
        labels=(),
    )
    plan = _plan(tmp_path, frame)

    plan.source_image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    plan.source_image_path.write_bytes(
        b"not-a-valid-image"
    )

    with pytest.raises(
        ValueError,
        match="could not be decoded or is corrupted",
    ):
        prepare_bdd100k_frame(
            plan,
            _schema(),
        )


def test_prepare_frame_rejects_unknown_category(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="unknown.jpg",
        attributes={},
        labels=(
            _label(category="unknown"),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    with pytest.raises(
        ValueError,
        match="Unknown BDD100K category",
    ):
        prepare_bdd100k_frame(
            plan,
            _schema(),
        )


def test_prepare_frame_rejects_out_of_bounds_box(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="outside.jpg",
        attributes={},
        labels=(
            _label(
                box=Bdd100kBoundingBox(
                    x1=10.0,
                    y1=10.0,
                    x2=201.0,
                    y2=50.0,
                ),
            ),
        ),
    )
    plan = _plan(tmp_path, frame)
    _write_image(plan.source_image_path)

    with pytest.raises(
        ValueError,
        match="outside the image",
    ):
        prepare_bdd100k_frame(
            plan,
            _schema(),
        )

def test_prepare_split_aggregates_frames_annotations_and_classes(
    tmp_path: Path,
) -> None:
    frames = (
        Bdd100kDetectionFrame(
            name="frame-01.jpg",
            attributes={},
            labels=(
                _label(
                    category="car",
                    label_id="car-1",
                ),
            ),
        ),
        Bdd100kDetectionFrame(
            name="frame-02.jpg",
            attributes={},
            labels=(
                _label(
                    category="person",
                    label_id="person-1",
                ),
                _label(
                    category="car",
                    label_id="car-2",
                ),
            ),
        ),
        Bdd100kDetectionFrame(
            name="frame-03.jpg",
            attributes={},
            labels=(),
        ),
    )

    plans = tuple(
        _plan(
            tmp_path,
            frame,
        )
        for frame in frames
    )

    for plan in plans:
        _write_image(
            plan.source_image_path
        )

    prepared = prepare_bdd100k_split(
        plans,
        _schema(),
    )

    assert prepared.split == "train"
    assert prepared.frame_count == 3
    assert prepared.annotation_count == 3
    assert prepared.class_ids == (0, 1)

    assert tuple(
        frame.plan.frame.name
        for frame in prepared.frames
    ) == (
        "frame-01.jpg",
        "frame-02.jpg",
        "frame-03.jpg",
    )

    assert tuple(
        frame.annotation_count
        for frame in prepared.frames
    ) == (
        1,
        2,
        0,
    )


def test_prepare_split_uses_requested_precision(
    tmp_path: Path,
) -> None:
    frame = Bdd100kDetectionFrame(
        name="precision.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    plan = _plan(
        tmp_path,
        frame,
    )
    _write_image(
        plan.source_image_path
    )

    prepared = prepare_bdd100k_split(
        (
            plan,
        ),
        _schema(),
        precision=3,
    )

    assert prepared.frames[0].label_content == (
        "1 0.300 0.300 0.400 0.400\n"
    )


def test_prepare_split_accepts_generator_input(
    tmp_path: Path,
) -> None:
    frames = (
        Bdd100kDetectionFrame(
            name=f"frame-{index}.jpg",
            attributes={},
            labels=(),
        )
        for index in range(2)
    )

    plans = tuple(
        _plan(
            tmp_path,
            frame,
        )
        for frame in frames
    )

    for plan in plans:
        _write_image(
            plan.source_image_path
        )

    plan_generator = (
        plan
        for plan in plans
    )

    prepared = prepare_bdd100k_split(
        plan_generator,
        _schema(),
    )

    assert prepared.frame_count == 2
    assert prepared.annotation_count == 0
    assert prepared.class_ids == ()


def test_prepare_split_rejects_empty_plan_collection() -> None:
    with pytest.raises(
        ValueError,
        match="must contain at least one frame plan",
    ):
        prepare_bdd100k_split(
            (),
            _schema(),
        )


def test_prepare_split_rejects_mixed_splits(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(),
    )
    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(),
    )

    train_plan = _plan(
        tmp_path,
        train_frame,
    )

    validation_plan = plan_bdd100k_frame(
        validation_frame,
        split="val",
        source_images_directory=tmp_path / "raw" / "val",
        images_root=tmp_path / "interim" / "images",
        labels_root=tmp_path / "interim" / "labels",
    )

    with pytest.raises(
        ValueError,
        match="must belong to the same split",
    ):
        prepare_bdd100k_split(
            (
                train_plan,
                validation_plan,
            ),
            _schema(),
        )


def test_prepare_split_failure_does_not_write_destinations(
    tmp_path: Path,
) -> None:
    valid_frame = Bdd100kDetectionFrame(
        name="valid.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    corrupted_frame = Bdd100kDetectionFrame(
        name="corrupted.jpg",
        attributes={},
        labels=(),
    )

    valid_plan = _plan(
        tmp_path,
        valid_frame,
    )
    corrupted_plan = _plan(
        tmp_path,
        corrupted_frame,
    )

    _write_image(
        valid_plan.source_image_path
    )

    corrupted_plan.source_image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    corrupted_plan.source_image_path.write_bytes(
        b"not-a-valid-image"
    )

    with pytest.raises(
        ValueError,
        match="could not be decoded or is corrupted",
    ):
        prepare_bdd100k_split(
            (
                valid_plan,
                corrupted_plan,
            ),
            _schema(),
        )

    for plan in (
        valid_plan,
        corrupted_plan,
    ):
        assert not plan.destination_image_path.exists()
        assert not plan.destination_label_path.exists()

def _validation_plan(
    tmp_path: Path,
    frame: Bdd100kDetectionFrame,
) -> Bdd100kFrameIngestionPlan:
    """Create a validation-split ingestion plan."""
    return plan_bdd100k_frame(
        frame,
        split="val",
        source_images_directory=tmp_path / "raw" / "val",
        images_root=tmp_path / "interim" / "images",
        labels_root=tmp_path / "interim" / "labels",
    )


def test_prepare_dataset_aggregates_splits_and_classes(
    tmp_path: Path,
) -> None:
    train_frames = (
        Bdd100kDetectionFrame(
            name="shared.jpg",
            attributes={},
            labels=(
                _label(
                    category="car",
                    label_id="car-1",
                ),
            ),
        ),
        Bdd100kDetectionFrame(
            name="train-empty.jpg",
            attributes={},
            labels=(),
        ),
    )

    validation_frame = Bdd100kDetectionFrame(
        name="shared.jpg",
        attributes={},
        labels=(
            _label(
                category="person",
                label_id="person-1",
            ),
        ),
    )

    train_plans = tuple(
        _plan(
            tmp_path,
            frame,
        )
        for frame in train_frames
    )

    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    for plan in (
        *train_plans,
        validation_plan,
    ):
        _write_image(
            plan.source_image_path
        )

    prepared = prepare_bdd100k_dataset(
        train_plans,
        (
            validation_plan,
        ),
        _schema(),
    )

    assert prepared.train.split == "train"
    assert prepared.validation.split == "val"

    assert prepared.train.frame_count == 2
    assert prepared.validation.frame_count == 1
    assert prepared.frame_count == 3

    assert prepared.train.annotation_count == 1
    assert prepared.validation.annotation_count == 1
    assert prepared.annotation_count == 2

    assert prepared.class_ids == (0, 1)

    assert tuple(
        split.split
        for split in prepared.splits
    ) == (
        "train",
        "val",
    )


def test_prepare_dataset_uses_precision_for_both_splits(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(
            _label(
                category="car",
            ),
        ),
    )

    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(
            _label(
                category="person",
            ),
        ),
    )

    train_plan = _plan(
        tmp_path,
        train_frame,
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    _write_image(
        train_plan.source_image_path
    )
    _write_image(
        validation_plan.source_image_path
    )

    prepared = prepare_bdd100k_dataset(
        (
            train_plan,
        ),
        (
            validation_plan,
        ),
        _schema(),
        precision=3,
    )

    assert prepared.train.frames[0].label_content == (
        "1 0.300 0.300 0.400 0.400\n"
    )

    assert prepared.validation.frames[0].label_content == (
        "0 0.300 0.300 0.400 0.400\n"
    )


def test_prepare_dataset_accepts_generator_inputs(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(),
    )
    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(),
    )

    train_plan = _plan(
        tmp_path,
        train_frame,
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    _write_image(
        train_plan.source_image_path
    )
    _write_image(
        validation_plan.source_image_path
    )

    prepared = prepare_bdd100k_dataset(
        (
            plan
            for plan in (
                train_plan,
            )
        ),
        (
            plan
            for plan in (
                validation_plan,
            )
        ),
        _schema(),
    )

    assert prepared.frame_count == 2
    assert prepared.annotation_count == 0
    assert prepared.class_ids == ()


def test_prepare_dataset_rejects_validation_plan_as_train(
    tmp_path: Path,
) -> None:
    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(),
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    with pytest.raises(
        ValueError,
        match="All train plans must belong",
    ):
        prepare_bdd100k_dataset(
            (
                validation_plan,
            ),
            (
                validation_plan,
            ),
            _schema(),
        )


def test_prepare_dataset_rejects_train_plan_as_validation(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(),
    )
    train_plan = _plan(
        tmp_path,
        train_frame,
    )

    with pytest.raises(
        ValueError,
        match="All validation plans must belong",
    ):
        prepare_bdd100k_dataset(
            (
                train_plan,
            ),
            (
                train_plan,
            ),
            _schema(),
        )


def test_prepare_dataset_rejects_empty_train_split(
    tmp_path: Path,
) -> None:
    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(),
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    with pytest.raises(
        ValueError,
        match="must contain at least one frame plan",
    ):
        prepare_bdd100k_dataset(
            (),
            (
                validation_plan,
            ),
            _schema(),
        )


def test_prepare_dataset_rejects_empty_validation_split(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(),
    )
    train_plan = _plan(
        tmp_path,
        train_frame,
    )

    _write_image(
        train_plan.source_image_path
    )

    with pytest.raises(
        ValueError,
        match="must contain at least one frame plan",
    ):
        prepare_bdd100k_dataset(
            (
                train_plan,
            ),
            (),
            _schema(),
        )


def test_prepare_dataset_failure_writes_no_destinations(
    tmp_path: Path,
) -> None:
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(
            _label(),
        ),
    )
    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(),
    )

    train_plan = _plan(
        tmp_path,
        train_frame,
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    _write_image(
        train_plan.source_image_path
    )

    validation_plan.source_image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    validation_plan.source_image_path.write_bytes(
        b"not-a-valid-image"
    )

    with pytest.raises(
        ValueError,
        match="could not be decoded or is corrupted",
    ):
        prepare_bdd100k_dataset(
            (
                train_plan,
            ),
            (
                validation_plan,
            ),
            _schema(),
        )

    for plan in (
        train_plan,
        validation_plan,
    ):
        assert not plan.destination_image_path.exists()
        assert not plan.destination_label_path.exists()

def _prepared_dataset_for_preflight(
    tmp_path: Path,
):
    """Create a prepared train and validation dataset."""
    train_frame = Bdd100kDetectionFrame(
        name="train.jpg",
        attributes={},
        labels=(
            _label(
                category="car",
                label_id="car-1",
            ),
        ),
    )

    validation_frame = Bdd100kDetectionFrame(
        name="validation.jpg",
        attributes={},
        labels=(
            _label(
                category="person",
                label_id="person-1",
            ),
        ),
    )

    train_plan = _plan(
        tmp_path,
        train_frame,
    )
    validation_plan = _validation_plan(
        tmp_path,
        validation_frame,
    )

    _write_image(
        train_plan.source_image_path
    )
    _write_image(
        validation_plan.source_image_path
    )

    return prepare_bdd100k_dataset(
        (
            train_plan,
        ),
        (
            validation_plan,
        ),
        _schema(),
    )


def test_preflight_returns_destinations_in_deterministic_order(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    result = preflight_bdd100k_destinations(
        prepared,
        overwrite=False,
    )

    train_frame = prepared.train.frames[0]
    validation_frame = prepared.validation.frames[0]

    assert result.destinations == (
        train_frame.plan.destination_image_path,
        train_frame.plan.destination_label_path,
        validation_frame.plan.destination_image_path,
        validation_frame.plan.destination_label_path,
    )

    assert result.destination_count == 4
    assert result.existing_destinations == ()
    assert result.existing_count == 0


def test_preflight_does_not_create_destination_directories(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    result = preflight_bdd100k_destinations(
        prepared
    )

    for destination in result.destinations:
        assert not destination.exists()
        assert not destination.parent.exists()


def test_preflight_rejects_existing_destinations_without_overwrite(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    image_destination = (
        prepared.train.frames[0]
        .plan.destination_image_path
    )
    label_destination = (
        prepared.validation.frames[0]
        .plan.destination_label_path
    )

    image_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    label_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_destination.write_bytes(
        b"existing-image"
    )
    label_destination.write_text(
        "existing-label\n",
        encoding="utf-8",
    )

    with pytest.raises(
        FileExistsError,
        match=r"2 dataset destination file\(s\)",
    ):
        preflight_bdd100k_destinations(
            prepared,
            overwrite=False,
        )

    assert image_destination.read_bytes() == (
        b"existing-image"
    )
    assert label_destination.read_text(
        encoding="utf-8"
    ) == "existing-label\n"


def test_preflight_reports_existing_destinations_with_overwrite(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    image_destination = (
        prepared.train.frames[0]
        .plan.destination_image_path
    )
    label_destination = (
        prepared.validation.frames[0]
        .plan.destination_label_path
    )

    image_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    label_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_destination.write_bytes(
        b"existing-image"
    )
    label_destination.write_text(
        "existing-label\n",
        encoding="utf-8",
    )

    result = preflight_bdd100k_destinations(
        prepared,
        overwrite=True,
    )

    assert result.destination_count == 4
    assert result.existing_count == 2
    assert result.existing_destinations == (
        image_destination,
        label_destination,
    )


def test_preflight_rejects_directory_destination(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    destination = (
        prepared.train.frames[0]
        .plan.destination_image_path
    )
    destination.mkdir(
        parents=True,
    )

    with pytest.raises(
        IsADirectoryError,
        match="must be a file path",
    ):
        preflight_bdd100k_destinations(
            prepared,
            overwrite=True,
        )


def test_preflight_rejects_non_directory_parent(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    blocking_path = tmp_path / "blocking-parent"
    blocking_path.write_bytes(
        b"not-a-directory"
    )

    train_frame = prepared.train.frames[0]

    blocked_plan = replace(
        train_frame.plan,
        destination_image_path=(
            blocking_path / "train.jpg"
        ),
    )

    blocked_frame = replace(
        train_frame,
        plan=blocked_plan,
    )

    blocked_train = replace(
        prepared.train,
        frames=(
            blocked_frame,
        ),
    )

    blocked_dataset = replace(
        prepared,
        train=blocked_train,
    )

    with pytest.raises(
        NotADirectoryError,
        match="parent path is not a directory",
    ):
        preflight_bdd100k_destinations(
            blocked_dataset
        )


def test_preflight_rejects_duplicate_destination(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    train_label = (
        prepared.train.frames[0]
        .plan.destination_label_path
    )
    validation_frame = (
        prepared.validation.frames[0]
    )

    duplicate_plan = replace(
        validation_frame.plan,
        destination_label_path=train_label,
    )

    duplicate_frame = replace(
        validation_frame,
        plan=duplicate_plan,
    )

    duplicate_validation = replace(
        prepared.validation,
        frames=(
            duplicate_frame,
        ),
    )

    duplicate_dataset = replace(
        prepared,
        validation=duplicate_validation,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate dataset destination path",
    ):
        preflight_bdd100k_destinations(
            duplicate_dataset
        )


def test_preflight_rejects_case_insensitive_duplicate(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    train_label = (
        prepared.train.frames[0]
        .plan.destination_label_path
    )
    validation_frame = (
        prepared.validation.frames[0]
    )

    case_variant = train_label.with_name(
        train_label.name.upper()
    )

    duplicate_plan = replace(
        validation_frame.plan,
        destination_label_path=case_variant,
    )

    duplicate_frame = replace(
        validation_frame,
        plan=duplicate_plan,
    )

    duplicate_validation = replace(
        prepared.validation,
        frames=(
            duplicate_frame,
        ),
    )

    duplicate_dataset = replace(
        prepared,
        validation=duplicate_validation,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate dataset destination path",
    ):
        preflight_bdd100k_destinations(
            duplicate_dataset
        )


@pytest.mark.parametrize(
    "invalid_overwrite",
    [
        1,
        "yes",
    ],
)
def test_preflight_rejects_invalid_overwrite(
    tmp_path: Path,
    invalid_overwrite: object,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    with pytest.raises(
        TypeError,
        match="'overwrite' must be a boolean",
    ):
        preflight_bdd100k_destinations(
            prepared,
            overwrite=invalid_overwrite,  # type: ignore[arg-type]
        )

def test_execute_dataset_writes_images_and_labels(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    result = execute_bdd100k_dataset(
        prepared,
        overwrite=False,
    )

    assert result.frame_count == 2
    assert result.destination_count == 4
    assert result.annotation_count == 2
    assert result.overwritten_count == 0
    assert result.overwritten_destinations == ()

    expected_images = tuple(
        frame.plan.destination_image_path
        for split in prepared.splits
        for frame in split.frames
    )
    expected_labels = tuple(
        frame.plan.destination_label_path
        for split in prepared.splits
        for frame in split.frames
    )

    assert result.image_paths == expected_images
    assert result.label_paths == expected_labels

    for split in prepared.splits:
        for frame in split.frames:
            assert (
                frame.plan.destination_image_path.read_bytes()
                == frame.plan.source_image_path.read_bytes()
            )
            assert (
                frame.plan.destination_label_path.read_text(
                    encoding="utf-8"
                )
                == frame.label_content
            )


def test_execute_dataset_writes_empty_label_file(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    validation_frame = (
        prepared.validation.frames[0]
    )

    empty_validation_frame = replace(
        validation_frame,
        converted_annotations=(),
        label_content="",
    )

    empty_validation_split = replace(
        prepared.validation,
        frames=(
            empty_validation_frame,
        ),
    )

    empty_dataset = replace(
        prepared,
        validation=empty_validation_split,
    )

    result = execute_bdd100k_dataset(
        empty_dataset
    )

    empty_label_path = (
        empty_validation_frame
        .plan.destination_label_path
    )

    assert empty_label_path.is_file()
    assert empty_label_path.read_text(
        encoding="utf-8"
    ) == ""

    assert result.annotation_count == 1


def test_execute_dataset_rejects_existing_file_without_overwrite(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    existing_destination = (
        prepared.train.frames[0]
        .plan.destination_image_path
    )
    existing_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    existing_destination.write_bytes(
        b"existing-content"
    )

    with pytest.raises(
        FileExistsError,
        match="overwrite is disabled",
    ):
        execute_bdd100k_dataset(
            prepared,
            overwrite=False,
        )

    assert existing_destination.read_bytes() == (
        b"existing-content"
    )

    remaining_destinations = tuple(
        destination
        for split in prepared.splits
        for frame in split.frames
        for destination in (
            frame.plan.destination_image_path,
            frame.plan.destination_label_path,
        )
        if destination != existing_destination
    )

    for destination in remaining_destinations:
        assert not destination.exists()


def test_execute_dataset_overwrites_existing_files(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    image_destination = (
        prepared.train.frames[0]
        .plan.destination_image_path
    )
    label_destination = (
        prepared.validation.frames[0]
        .plan.destination_label_path
    )

    image_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    label_destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_destination.write_bytes(
        b"old-image"
    )
    label_destination.write_text(
        "old-label\n",
        encoding="utf-8",
    )

    result = execute_bdd100k_dataset(
        prepared,
        overwrite=True,
    )

    assert result.overwritten_count == 2
    assert result.overwritten_destinations == (
        image_destination,
        label_destination,
    )

    assert image_destination.read_bytes() == (
        prepared.train.frames[0]
        .plan.source_image_path.read_bytes()
    )

    assert label_destination.read_text(
        encoding="utf-8"
    ) == prepared.validation.frames[0].label_content


def test_execute_dataset_rolls_back_new_files_on_failure(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    from edge_traffic_vision.data import (
        ingestion_engine,
    )

    original_write = (
        ingestion_engine.atomic_write_text
    )
    write_count = 0

    def failing_write(
        path: str | Path,
        content: str,
        *,
        overwrite: bool = True,
        encoding: str = "utf-8",
    ) -> Path:
        nonlocal write_count
        write_count += 1

        if write_count == 2:
            raise OSError(
                "simulated label failure"
            )

        return original_write(
            path,
            content,
            overwrite=overwrite,
            encoding=encoding,
        )

    with patch(
        "edge_traffic_vision.data.ingestion_engine."
        "atomic_write_text",
        side_effect=failing_write,
    ), pytest.raises(
        OSError,
        match="simulated label failure",
    ):
        execute_bdd100k_dataset(
            prepared,
            overwrite=False,
        )

    for split in prepared.splits:
        for frame in split.frames:
            assert not (
                frame.plan.destination_image_path
            ).exists()
            assert not (
                frame.plan.destination_label_path
            ).exists()

    assert not (
        tmp_path / "interim" / "images"
    ).exists()
    assert not (
        tmp_path / "interim" / "labels"
    ).exists()


def test_execute_dataset_restores_overwritten_files_on_failure(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    destinations = tuple(
        destination
        for split in prepared.splits
        for frame in split.frames
        for destination in (
            frame.plan.destination_image_path,
            frame.plan.destination_label_path,
        )
    )

    original_contents: dict[Path, bytes] = {}

    for index, destination in enumerate(
        destinations
    ):
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        original_content = (
            f"original-{index}".encode()
        )
        destination.write_bytes(
            original_content
        )
        original_contents[destination] = (
            original_content
        )

    from edge_traffic_vision.data import (
        ingestion_engine,
    )

    original_write = (
        ingestion_engine.atomic_write_text
    )
    write_count = 0

    def failing_write(
        path: str | Path,
        content: str,
        *,
        overwrite: bool = True,
        encoding: str = "utf-8",
    ) -> Path:
        nonlocal write_count
        write_count += 1

        if write_count == 2:
            raise OSError(
                "simulated overwrite failure"
            )

        return original_write(
            path,
            content,
            overwrite=overwrite,
            encoding=encoding,
        )

    with patch(
        "edge_traffic_vision.data.ingestion_engine."
        "atomic_write_text",
        side_effect=failing_write,
    ), pytest.raises(
        OSError,
        match="simulated overwrite failure",
    ):
        execute_bdd100k_dataset(
            prepared,
            overwrite=True,
        )

    for destination, original_content in (
        original_contents.items()
    ):
        assert destination.read_bytes() == (
            original_content
        )

def test_execute_dataset_writes_manifest_transactionally(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    result = execute_bdd100k_dataset(
        prepared,
        manifest_path=manifest_path,
        image_transfer_mode="copy",
    )

    assert result.manifest_path == manifest_path
    assert manifest_path.is_file()

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as manifest_file:
        rows = list(
            csv.DictReader(
                manifest_file
            )
        )

    assert len(rows) == 2
    assert tuple(
        row["split"]
        for row in rows
    ) == (
        "train",
        "val",
    )

    assert tuple(
        row["image_name"]
        for row in rows
    ) == (
        prepared.train.frames[0].plan.frame.name,
        prepared.validation.frames[0].plan.frame.name,
    )


def test_execute_dataset_rejects_existing_manifest_before_writing(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    manifest_path.write_text(
        "existing-manifest\n",
        encoding="utf-8",
    )

    with pytest.raises(
        FileExistsError,
        match="Manifest destination already exists",
    ):
        execute_bdd100k_dataset(
            prepared,
            manifest_path=manifest_path,
            overwrite=False,
        )

    assert manifest_path.read_text(
        encoding="utf-8"
    ) == "existing-manifest\n"

    for split in prepared.splits:
        for frame in split.frames:
            assert not (
                frame.plan.destination_image_path
            ).exists()
            assert not (
                frame.plan.destination_label_path
            ).exists()


def test_execute_dataset_rolls_back_when_manifest_write_fails(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    from edge_traffic_vision.data import (
        ingestion_engine,
    )

    original_write = (
        ingestion_engine.atomic_write_text
    )

    def failing_manifest_write(
        path: str | Path,
        content: str,
        *,
        overwrite: bool = True,
        encoding: str = "utf-8",
    ) -> Path:
        if Path(path) == manifest_path:
            raise OSError(
                "simulated manifest failure"
            )

        return original_write(
            path,
            content,
            overwrite=overwrite,
            encoding=encoding,
        )

    with (
        patch(
            "edge_traffic_vision.data.ingestion_engine."
            "atomic_write_text",
            side_effect=failing_manifest_write,
        ),
        pytest.raises(
            OSError,
            match="simulated manifest failure",
        ),
    ):
        execute_bdd100k_dataset(
            prepared,
            manifest_path=manifest_path,
            overwrite=False,
        )

    for split in prepared.splits:
        for frame in split.frames:
            assert not (
                frame.plan.destination_image_path
            ).exists()
            assert not (
                frame.plan.destination_label_path
            ).exists()

    assert not manifest_path.exists()
    assert not (
        tmp_path / "interim" / "images"
    ).exists()
    assert not (
        tmp_path / "interim" / "labels"
    ).exists()


def test_execute_dataset_restores_manifest_and_outputs_on_failure(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset_for_preflight(
        tmp_path
    )

    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    destinations = [
        destination
        for split in prepared.splits
        for frame in split.frames
        for destination in (
            frame.plan.destination_image_path,
            frame.plan.destination_label_path,
        )
    ]

    destinations.append(
        manifest_path
    )

    original_contents: dict[Path, bytes] = {}

    for index, destination in enumerate(
        destinations
    ):
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        original_content = (
            f"original-{index}".encode()
        )

        destination.write_bytes(
            original_content
        )

        original_contents[destination] = (
            original_content
        )

    from edge_traffic_vision.data import (
        ingestion_engine,
    )

    original_write = (
        ingestion_engine.atomic_write_text
    )

    def write_then_fail_manifest(
        path: str | Path,
        content: str,
        *,
        overwrite: bool = True,
        encoding: str = "utf-8",
    ) -> Path:
        written_path = original_write(
            path,
            content,
            overwrite=overwrite,
            encoding=encoding,
        )

        if Path(path) == manifest_path:
            raise OSError(
                "simulated post-write manifest failure"
            )

        return written_path

    with (
        patch(
            "edge_traffic_vision.data.ingestion_engine."
            "atomic_write_text",
            side_effect=write_then_fail_manifest,
        ),
        pytest.raises(
            OSError,
            match="post-write manifest failure",
        ),
    ):
        execute_bdd100k_dataset(
            prepared,
            manifest_path=manifest_path,
            overwrite=True,
        )

    for destination, original_content in (
        original_contents.items()
    ):
        assert destination.read_bytes() == (
            original_content
        )
