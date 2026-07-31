from pathlib import Path

import pytest

from edge_traffic_vision.data.inventory import (
    build_inventory,
    discover_files,
)
from edge_traffic_vision.data.validator import (
    DatasetSettings,
    DatasetValidationConfig,
    ReportingSettings,
    ValidationSettings,
)


def _config(
    images_directory: Path,
    labels_directory: Path,
) -> DatasetValidationConfig:
    return DatasetValidationConfig(
        version=1,
        dataset=DatasetSettings(
            annotation_format="yolo",
            images_directory=images_directory,
            labels_directory=labels_directory,
            matching_strategy="filename_stem",
            class_count=None,
        ),
        validation=ValidationSettings(
            require_label_for_each_image=True,
            require_image_for_each_label=True,
            allow_empty_label_files=True,
            verify_image_readability=True,
            check_normalized_coordinates=True,
            check_positive_box_dimensions=True,
            check_duplicate_annotations=True,
            minimum_image_width=32,
            minimum_image_height=32,
            allowed_image_extensions=(
                ".jpg",
                ".jpeg",
                ".png",
            ),
        ),
        reporting=ReportingSettings(
            output_directory=images_directory.parent / "reports",
            json_filename="validation_report.json",
            csv_filename="validation_issues.csv",
            fail_on_error=True,
        ),
    )


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_discover_files_filters_extensions_recursively(
    tmp_path: Path,
) -> None:
    images_directory = tmp_path / "images"

    _touch(images_directory / "road" / "frame_02.PNG")
    _touch(images_directory / "frame_01.jpg")
    _touch(images_directory / "notes.txt")

    discovered = discover_files(
        images_directory,
        (".jpg", ".png"),
    )

    assert [path.name for path in discovered] == [
        "frame_01.jpg",
        "frame_02.PNG",
    ]


def test_build_inventory_reports_pairing_status(
    tmp_path: Path,
) -> None:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    _touch(images_directory / "matched.jpg")
    _touch(images_directory / "missing.png")
    _touch(labels_directory / "matched.txt")
    _touch(labels_directory / "orphan.txt")

    inventory = build_inventory(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert inventory.image_count == 2
    assert inventory.label_count == 2
    assert inventory.matched_keys == ("matched",)
    assert inventory.missing_label_keys == ("missing",)
    assert inventory.orphan_label_keys == ("orphan",)


def test_build_inventory_preserves_relative_subdirectories(
    tmp_path: Path,
) -> None:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    _touch(images_directory / "city_a" / "frame.jpg")
    _touch(labels_directory / "city_a" / "frame.txt")

    inventory = build_inventory(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert inventory.matched_keys == ("city_a/frame",)
    assert inventory.matched_count == 1


def test_build_inventory_matches_keys_case_insensitively(
    tmp_path: Path,
) -> None:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    _touch(images_directory / "Scene.JPG")
    _touch(labels_directory / "scene.txt")

    inventory = build_inventory(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert inventory.matched_keys == ("scene",)


def test_build_inventory_detects_duplicate_image_stems(
    tmp_path: Path,
) -> None:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    _touch(images_directory / "frame.jpg")
    _touch(images_directory / "frame.png")
    _touch(labels_directory / "frame.txt")

    inventory = build_inventory(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert inventory.duplicate_image_keys == ("frame",)
    assert inventory.duplicate_label_keys == ()


def test_discover_files_rejects_missing_directory(
    tmp_path: Path,
) -> None:
    missing_directory = tmp_path / "missing"

    with pytest.raises(
        NotADirectoryError,
        match="Dataset directory not found",
    ):
        discover_files(
            missing_directory,
            (".jpg",),
        )