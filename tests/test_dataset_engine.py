from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from edge_traffic_vision.data.engine import run_validation
from edge_traffic_vision.data.validator import (
    DatasetSettings,
    DatasetValidationConfig,
    ReportingSettings,
    ValidationSettings,
)


def _directories(
    tmp_path: Path,
) -> tuple[Path, Path]:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    images_directory.mkdir(parents=True)
    labels_directory.mkdir(parents=True)

    return images_directory, labels_directory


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
            class_count=3,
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
                ".png",
            ),
        ),
        reporting=ReportingSettings(
            output_directory=tmp_path_for_reports(
                images_directory,
            ),
            json_filename="validation_report.json",
            csv_filename="validation_issues.csv",
            fail_on_error=True,
        ),
    )


def tmp_path_for_reports(
    images_directory: Path,
) -> Path:
    return images_directory.parent / "reports"


def _write_image(
    path: Path,
    *,
    width: int = 64,
    height: int = 64,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        path.suffix,
        image,
    )

    assert success is True
    path.write_bytes(encoded.tobytes())


def _write_label(
    path: Path,
    content: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_run_validation_accepts_valid_dataset(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    _write_image(images_directory / "frame.png")
    _write_label(
        labels_directory / "frame.txt",
        "0 0.5 0.5 0.2 0.3\n"
        "2 0.4 0.4 0.1 0.1\n",
    )

    result = run_validation(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert result.is_valid is True
    assert result.inventory.image_count == 1
    assert result.inventory.label_count == 1
    assert result.inventory.matched_count == 1
    assert result.annotation_count == 2
    assert result.class_distribution == (
        (0, 1),
        (2, 1),
    )
    assert result.issues == ()


def test_run_validation_rejects_empty_dataset(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    result = run_validation(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert result.is_valid is False
    assert result.issue_count == 1
    assert result.issues[0].code == "empty_dataset"


def test_run_validation_reports_pairing_issues(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    _write_image(images_directory / "matched.png")
    _write_image(images_directory / "missing.png")

    _write_label(
        labels_directory / "matched.txt",
        "1 0.5 0.5 0.2 0.2\n",
    )
    _write_label(
        labels_directory / "orphan.txt",
        "0 0.5 0.5 0.2 0.2\n",
    )

    result = run_validation(
        _config(
            images_directory,
            labels_directory,
        )
    )

    issue_codes = {
        issue.code
        for issue in result.issues
    }

    assert result.is_valid is False
    assert issue_codes == {
        "missing_label",
        "orphan_label",
    }


def test_run_validation_propagates_file_issues(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    image_path = images_directory / "frame.jpg"
    image_path.write_bytes(b"corrupted-image")

    _write_label(
        labels_directory / "frame.txt",
        "invalid label line\n",
    )

    result = run_validation(
        _config(
            images_directory,
            labels_directory,
        )
    )

    issue_codes = {
        issue.code
        for issue in result.issues
    }

    assert result.is_valid is False
    assert issue_codes == {
        "unreadable_image",
        "invalid_field_count",
    }


def test_run_validation_respects_disabled_pairing_rules(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    _write_image(images_directory / "image_only.png")
    _write_label(
        labels_directory / "label_only.txt",
        "",
    )

    config = _config(
        images_directory,
        labels_directory,
    )

    config = replace(
        config,
        validation=replace(
            config.validation,
            require_label_for_each_image=False,
            require_image_for_each_label=False,
        ),
    )

    result = run_validation(config)

    assert result.is_valid is True
    assert result.issues == ()


def test_run_validation_reports_duplicate_image_stem(
    tmp_path: Path,
) -> None:
    images_directory, labels_directory = _directories(
        tmp_path
    )

    _write_image(images_directory / "frame.jpg")
    _write_image(images_directory / "frame.png")
    _write_label(
        labels_directory / "frame.txt",
        "0 0.5 0.5 0.2 0.2\n",
    )

    result = run_validation(
        _config(
            images_directory,
            labels_directory,
        )
    )

    assert result.is_valid is False
    assert result.inventory.duplicate_image_keys == (
        "frame",
    )
    assert any(
        issue.code == "duplicate_image_stem"
        for issue in result.issues
    )