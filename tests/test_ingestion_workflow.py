from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edge_traffic_vision.data.bdd100k_balanced_selection import (
    Bdd100kBalancedFrameSelection,
)
from edge_traffic_vision.data.ingestion_cli import (
    main as ingestion_main,
)
from edge_traffic_vision.data.ingestion_workflow import (
    run_bdd100k_ingestion,
)


def _write_image(path: Path) -> None:
    """Write one valid synthetic image."""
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


def _write_annotations(
    path: Path,
    *,
    image_name: str,
    category: str,
) -> None:
    """Write one synthetic BDD100K annotation file."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = [
        {
            "name": image_name,
            "attributes": {},
            "labels": [
                {
                    "id": f"{category}-1",
                    "category": category,
                    "attributes": {},
                    "box2d": {
                        "x1": 20.0,
                        "y1": 10.0,
                        "x2": 100.0,
                        "y2": 60.0,
                    },
                }
            ],
        }
    ]

    path.write_text(
        json.dumps(
            payload
        ),
        encoding="utf-8",
    )


def _quoted_path(path: Path) -> str:
    """Return a portable quoted YAML path."""
    return json.dumps(
        path.as_posix()
    )


def _build_ingestion_fixture(
    tmp_path: Path,
    *,
    config_class_count: int = 2,
) -> tuple[Path, Path, Path, Path]:
    """Create a complete synthetic ingestion fixture."""
    train_images = (
        tmp_path / "raw" / "images" / "train"
    )
    validation_images = (
        tmp_path / "raw" / "images" / "val"
    )
    train_annotations = (
        tmp_path / "raw" / "labels" / "train.json"
    )
    validation_annotations = (
        tmp_path / "raw" / "labels" / "val.json"
    )

    train_image = train_images / "train-car.jpg"
    validation_image = (
        validation_images / "val-person.jpg"
    )

    _write_image(
        train_image
    )
    _write_image(
        validation_image
    )

    _write_annotations(
        train_annotations,
        image_name=train_image.name,
        category="car",
    )
    _write_annotations(
        validation_annotations,
        image_name=validation_image.name,
        category="person",
    )

    schema_path = (
        tmp_path / "configs" / "class_schema.yaml"
    )
    schema_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    schema_path.write_text(
        """version: 1
dataset: bdd100k
class_count: 2

classes:
  0: person
  1: car

source_mapping:
  person: 0
  car: 1

policy:
  preserve_native_categories: true
  unknown_category: error
""",
        encoding="utf-8",
    )

    images_root = (
        tmp_path / "interim" / "images"
    )
    labels_root = (
        tmp_path / "interim" / "labels"
    )
    manifest_path = (
        tmp_path
        / "metadata"
        / "ingestion_manifest.csv"
    )

    config_path = (
        tmp_path
        / "configs"
        / "dataset_ingestion.yaml"
    )

    config_path.write_text(
        f"""version: 1

source:
  dataset: bdd100k
  task: object_detection
  format: bdd100k_json
  train_images_directory: {_quoted_path(train_images)}
  validation_images_directory: {_quoted_path(validation_images)}
  train_annotations_file: {_quoted_path(train_annotations)}
  validation_annotations_file: {_quoted_path(validation_annotations)}

selection:
  mode: pilot
  strategy: class_coverage_then_seeded_random
  random_seed: 42
  train_image_limit: 1
  validation_image_limit: 1
  preserve_source_splits: true
  require_all_classes: false

schema:
  path: {_quoted_path(schema_path)}
  class_count: {config_class_count}
  unknown_category: error

output:
  images_root: {_quoted_path(images_root)}
  labels_root: {_quoted_path(labels_root)}
  manifest_path: {_quoted_path(manifest_path)}

policy:
  image_transfer_mode: copy
  overwrite_existing: false
  verify_source_files: true
  deterministic_selection: true
""",
        encoding="utf-8",
    )

    return (
        config_path,
        images_root,
        labels_root,
        manifest_path,
    )


def _configure_balanced_selection(
    config_path: Path,
    *,
    require_minimum_annotations: bool,
) -> None:
    """Enable annotation-balanced selection in a fixture."""
    raw_config = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )
    raw_config["selection"]["strategy"] = (
        "annotation_balanced_then_seeded_random"
    )
    raw_config["selection"]["minimum_annotations_per_class"] = 1
    raw_config["selection"]["require_minimum_annotations"] = (
        require_minimum_annotations
    )

    config_path.write_text(
        yaml.safe_dump(raw_config, sort_keys=False),
        encoding="utf-8",
    )


def test_workflow_dry_run_is_side_effect_free(
    tmp_path: Path,
) -> None:
    (
        config_path,
        images_root,
        labels_root,
        manifest_path,
    ) = _build_ingestion_fixture(
        tmp_path
    )

    result = run_bdd100k_ingestion(
        config_path,
        dry_run=True,
    )

    assert result.dry_run is True
    assert result.execution is None
    assert result.frame_count == 2
    assert result.annotation_count == 2
    assert result.class_ids == (
        0,
        1,
    )

    assert not images_root.exists()
    assert not labels_root.exists()
    assert not manifest_path.exists()


def test_workflow_executes_complete_ingestion(
    tmp_path: Path,
) -> None:
    (
        config_path,
        images_root,
        labels_root,
        manifest_path,
    ) = _build_ingestion_fixture(
        tmp_path
    )

    result = run_bdd100k_ingestion(
        config_path
    )

    assert result.dry_run is False
    assert result.execution is not None
    assert result.execution.frame_count == 2
    assert result.execution.destination_count == 4
    assert result.execution.manifest_path == (
        manifest_path
    )

    assert (
        images_root / "train" / "train-car.jpg"
    ).is_file()
    assert (
        images_root / "val" / "val-person.jpg"
    ).is_file()

    train_label = (
        labels_root / "train" / "train-car.txt"
    )
    validation_label = (
        labels_root / "val" / "val-person.txt"
    )

    assert train_label.read_text(
        encoding="utf-8"
    ).startswith(
        "1 "
    )
    assert validation_label.read_text(
        encoding="utf-8"
    ).startswith(
        "0 "
    )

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


def test_workflow_overwrite_override_replaces_outputs(
    tmp_path: Path,
) -> None:
    (
        config_path,
        images_root,
        _,
        manifest_path,
    ) = _build_ingestion_fixture(
        tmp_path
    )

    first_result = run_bdd100k_ingestion(
        config_path
    )

    assert first_result.execution is not None

    train_output = (
        images_root / "train" / "train-car.jpg"
    )
    train_source = (
        tmp_path
        / "raw"
        / "images"
        / "train"
        / "train-car.jpg"
    )

    train_output.write_bytes(
        b"stale-image"
    )
    manifest_path.write_text(
        "stale-manifest\n",
        encoding="utf-8",
    )

    second_result = run_bdd100k_ingestion(
        config_path,
        overwrite=True,
    )

    assert second_result.execution is not None
    assert (
        second_result.execution.overwritten_count
        == 5
    )
    assert train_output.read_bytes() == (
        train_source.read_bytes()
    )
    assert manifest_path.read_text(
        encoding="utf-8"
    ).startswith(
        "split,"
    )


def test_workflow_rejects_schema_count_mismatch(
    tmp_path: Path,
) -> None:
    config_path, _, _, _ = (
        _build_ingestion_fixture(
            tmp_path,
            config_class_count=3,
        )
    )

    with pytest.raises(
        ValueError,
        match="Class schema count does not match",
    ):
        run_bdd100k_ingestion(
            config_path,
            dry_run=True,
        )


def test_ingestion_cli_reports_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _, _, _ = (
        _build_ingestion_fixture(
            tmp_path
        )
    )

    exit_code = ingestion_main(
        [
            "--config",
            str(config_path),
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert (
        "BDD100K ingestion DRY RUN: PASS"
        in captured.out
    )
    assert "Selected frames: train=1" in (
        captured.out
    )
    assert captured.err == ""


def test_ingestion_cli_returns_error_for_missing_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_config = (
        tmp_path / "missing.yaml"
    )

    exit_code = ingestion_main(
        [
            "--config",
            str(missing_config),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 1
    assert "BDD100K ingestion failed:" in (
        captured.err
    )


def test_workflow_routes_balanced_selection_strategy(
    tmp_path: Path,
) -> None:
    config_path, _, _, _ = _build_ingestion_fixture(tmp_path)
    _configure_balanced_selection(
        config_path,
        require_minimum_annotations=False,
    )

    result = run_bdd100k_ingestion(
        config_path,
        dry_run=True,
    )

    assert isinstance(
        result.preparation.train_selection,
        Bdd100kBalancedFrameSelection,
    )
    assert isinstance(
        result.preparation.validation_selection,
        Bdd100kBalancedFrameSelection,
    )
    assert (
        result.preparation.train_selection.class_annotation_counts
        == ((0, 0), (1, 1))
    )
    assert (
        result.preparation.validation_selection.class_annotation_counts
        == ((0, 1), (1, 0))
    )


def test_workflow_enforces_required_balanced_target(
    tmp_path: Path,
) -> None:
    config_path, _, _, _ = _build_ingestion_fixture(tmp_path)
    _configure_balanced_selection(
        config_path,
        require_minimum_annotations=True,
    )

    with pytest.raises(
        ValueError,
        match="minimum annotation target could not be met",
    ):
        run_bdd100k_ingestion(
            config_path,
            dry_run=True,
        )
