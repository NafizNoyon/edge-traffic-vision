from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.class_schema import (
    load_class_schema,
)
from edge_traffic_vision.data.ingestion_engine import (
    PreparedBdd100kDatasetIngestion,
    prepare_bdd100k_dataset,
)
from edge_traffic_vision.data.ingestion_manifest import (
    BDD100K_MANIFEST_COLUMNS,
    build_bdd100k_manifest_rows,
    serialize_bdd100k_manifest,
    write_bdd100k_manifest,
)
from edge_traffic_vision.data.ingestion_planning import (
    plan_bdd100k_frame,
)


def _write_image(path: Path) -> None:
    """Write a valid synthetic image."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = np.zeros(
        (
            100,
            200,
            3,
        ),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
    )

    assert success
    encoded.tofile(
        str(path)
    )


def _prepared_dataset(
    tmp_path: Path,
) -> PreparedBdd100kDatasetIngestion:
    """Create a prepared train and validation dataset."""
    train_frame = Bdd100kDetectionFrame(
        name="train-car.jpg",
        attributes={},
        labels=(
            Bdd100kDetectionLabel(
                label_id="car-1",
                category="car",
                box=Bdd100kBoundingBox(
                    x1=20.0,
                    y1=10.0,
                    x2=100.0,
                    y2=50.0,
                ),
                attributes={},
            ),
        ),
    )

    validation_frame = Bdd100kDetectionFrame(
        name="validation-empty.jpg",
        attributes={},
        labels=(),
    )

    train_source_directory = (
        tmp_path / "raw" / "train"
    )
    validation_source_directory = (
        tmp_path / "raw" / "val"
    )

    train_plan = plan_bdd100k_frame(
        train_frame,
        split="train",
        source_images_directory=(
            train_source_directory
        ),
        images_root=(
            tmp_path
            / "interim"
            / "images"
        ),
        labels_root=(
            tmp_path
            / "interim"
            / "labels"
        ),
    )

    validation_plan = plan_bdd100k_frame(
        validation_frame,
        split="val",
        source_images_directory=(
            validation_source_directory
        ),
        images_root=(
            tmp_path
            / "interim"
            / "images"
        ),
        labels_root=(
            tmp_path
            / "interim"
            / "labels"
        ),
    )

    _write_image(
        train_plan.source_image_path
    )
    _write_image(
        validation_plan.source_image_path
    )

    schema = load_class_schema(
        "configs/class_schema.yaml"
    )

    return prepare_bdd100k_dataset(
        (
            train_plan,
        ),
        (
            validation_plan,
        ),
        schema,
    )


def test_build_manifest_rows_preserves_split_order(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )

    rows = build_bdd100k_manifest_rows(
        prepared
    )

    assert tuple(
        row.split
        for row in rows
    ) == (
        "train",
        "val",
    )

    assert tuple(
        row.image_name
        for row in rows
    ) == (
        "train-car.jpg",
        "validation-empty.jpg",
    )


def test_build_manifest_rows_records_metadata(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )

    train_row, validation_row = (
        build_bdd100k_manifest_rows(
            prepared
        )
    )

    assert train_row.width == 200
    assert train_row.height == 100
    assert train_row.channels == 3
    assert train_row.annotation_count == 1
    assert train_row.class_ids == (2,)
    assert train_row.source_categories == (
        "car",
    )
    assert train_row.image_transfer_mode == "copy"

    assert validation_row.annotation_count == 0
    assert validation_row.class_ids == ()
    assert validation_row.source_categories == ()


def test_serialize_manifest_produces_deterministic_csv(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )

    content = serialize_bdd100k_manifest(
        prepared
    )

    assert "\r\n" not in content
    assert content.endswith(
        "\n"
    )

    reader = csv.DictReader(
        StringIO(content)
    )
    rows = list(
        reader
    )

    assert reader.fieldnames == list(
        BDD100K_MANIFEST_COLUMNS
    )

    assert len(rows) == 2

    assert rows[0]["split"] == "train"
    assert rows[0]["image_name"] == (
        "train-car.jpg"
    )
    assert rows[0]["annotation_count"] == "1"
    assert rows[0]["class_ids"] == "2"
    assert rows[0]["source_categories"] == "car"

    assert rows[1]["split"] == "val"
    assert rows[1]["annotation_count"] == "0"
    assert rows[1]["class_ids"] == ""
    assert rows[1]["source_categories"] == ""


def test_manifest_serialization_is_side_effect_free(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )

    serialize_bdd100k_manifest(
        prepared
    )

    for split in prepared.splits:
        for frame in split.frames:
            assert not (
                frame.plan.destination_image_path
            ).exists()
            assert not (
                frame.plan.destination_label_path
            ).exists()


def test_write_manifest_creates_atomic_csv(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )
    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    written_path = write_bdd100k_manifest(
        prepared,
        manifest_path,
        overwrite=False,
    )

    assert written_path == manifest_path
    assert manifest_path.is_file()

    rows = list(
        csv.DictReader(
            StringIO(
                manifest_path.read_text(
                    encoding="utf-8"
                )
            )
        )
    )

    assert len(rows) == 2


def test_write_manifest_respects_overwrite_policy(
    tmp_path: Path,
) -> None:
    prepared = _prepared_dataset(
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
    ):
        write_bdd100k_manifest(
            prepared,
            manifest_path,
            overwrite=False,
        )

    assert manifest_path.read_text(
        encoding="utf-8"
    ) == "existing-manifest\n"


@pytest.mark.parametrize(
    "invalid_mode",
    [
        "move",
        "link",
        "",
    ],
)
def test_manifest_rejects_unsupported_transfer_mode(
    tmp_path: Path,
    invalid_mode: str,
) -> None:
    prepared = _prepared_dataset(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="Unsupported image transfer mode",
    ):
        serialize_bdd100k_manifest(
            prepared,
            image_transfer_mode=invalid_mode,
        )
