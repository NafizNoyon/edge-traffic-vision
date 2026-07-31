import csv
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_traffic_vision.data.engine import run_validation
from edge_traffic_vision.data.reporting import (
    build_report_payload,
    write_validation_reports,
)
from edge_traffic_vision.data.validator import (
    DatasetSettings,
    DatasetValidationConfig,
    ReportingSettings,
    ValidationSettings,
)


def _config(
    tmp_path: Path,
) -> DatasetValidationConfig:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"

    images_directory.mkdir(parents=True)
    labels_directory.mkdir(parents=True)

    return DatasetValidationConfig(
        version=1,
        dataset=DatasetSettings(
            annotation_format="yolo",
            images_directory=images_directory,
            labels_directory=labels_directory,
            matching_strategy="filename_stem",
            class_count=2,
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
            output_directory=tmp_path / "reports",
            json_filename="validation_report.json",
            csv_filename="validation_issues.csv",
            fail_on_error=True,
        ),
    )


def _write_image(
    path: Path,
) -> None:
    image = np.zeros(
        (64, 96, 3),
        dtype=np.uint8,
    )

    success, encoded_image = cv2.imencode(
        path.suffix,
        image,
    )

    assert success is True
    path.write_bytes(encoded_image.tobytes())


def _create_valid_dataset(
    config: DatasetValidationConfig,
) -> None:
    _write_image(
        config.dataset.images_directory / "frame.png"
    )

    (
        config.dataset.labels_directory / "frame.txt"
    ).write_text(
        "0 0.5 0.5 0.2 0.3\n"
        "1 0.4 0.4 0.1 0.1\n",
        encoding="utf-8",
    )


def test_build_report_payload_contains_dataset_summary(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    _create_valid_dataset(config)

    result = run_validation(config)

    payload = build_report_payload(
        result,
        config,
        generated_at=datetime(
            2026,
            1,
            2,
            3,
            4,
            5,
            tzinfo=UTC,
        ),
    )

    assert payload["schema_version"] == 1
    assert payload["generated_at"] == (
        "2026-01-02T03:04:05Z"
    )
    assert payload["status"] == "valid"

    assert payload["summary"] == {
        "valid": True,
        "image_count": 1,
        "label_count": 1,
        "matched_pair_count": 1,
        "annotation_count": 2,
        "issue_count": 0,
        "error_count": 0,
        "warning_count": 0,
    }

    assert payload["class_distribution"] == [
        {
            "class_id": 0,
            "annotation_count": 1,
        },
        {
            "class_id": 1,
            "annotation_count": 1,
        },
    ]


def test_write_validation_reports_writes_invalid_result(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    result = run_validation(config)

    paths = write_validation_reports(
        result,
        config,
        generated_at=datetime(
            2026,
            1,
            1,
            tzinfo=UTC,
        ),
    )

    payload = json.loads(
        paths.json_path.read_text(
            encoding="utf-8",
        )
    )

    with paths.csv_path.open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        rows = list(
            csv.DictReader(csv_file)
        )

    assert paths.json_path.is_file()
    assert paths.csv_path.is_file()
    assert payload["status"] == "invalid"
    assert payload["summary"]["issue_count"] == 1
    assert payload["issues"][0]["code"] == (
        "empty_dataset"
    )
    assert len(rows) == 1
    assert rows[0]["code"] == "empty_dataset"
    assert rows[0]["severity"] == "error"


def test_valid_dataset_csv_contains_only_header(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    _create_valid_dataset(config)

    result = run_validation(config)
    paths = write_validation_reports(
        result,
        config,
    )

    with paths.csv_path.open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        rows = list(
            csv.DictReader(csv_file)
        )

    assert result.is_valid is True
    assert rows == []


def test_build_report_payload_rejects_naive_datetime(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    result = run_validation(config)

    with pytest.raises(
        ValueError,
        match="timezone-aware",
    ):
        build_report_payload(
            result,
            config,
            generated_at=datetime(
                2026,
                1,
                1,
                tzinfo=UTC,
            ).replace(tzinfo=None),
        )


def test_write_reports_rejects_path_traversal_filename(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    result = run_validation(config)

    config = replace(
        config,
        reporting=replace(
            config.reporting,
            json_filename="../report.json",
        ),
    )

    with pytest.raises(
        ValueError,
        match="simple file names",
    ):
        write_validation_reports(
            result,
            config,
        )


def test_write_reports_rejects_wrong_csv_suffix(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    result = run_validation(config)

    config = replace(
        config,
        reporting=replace(
            config.reporting,
            csv_filename="validation_issues.json",
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"must end with '\.csv'",
    ):
        write_validation_reports(
            result,
            config,
        )


def test_write_reports_atomically_overwrites_old_files(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    result = run_validation(config)

    config.reporting.output_directory.mkdir(
        parents=True,
    )

    json_path = (
        config.reporting.output_directory
        / config.reporting.json_filename
    )
    csv_path = (
        config.reporting.output_directory
        / config.reporting.csv_filename
    )

    json_path.write_text(
        "stale-json",
        encoding="utf-8",
    )
    csv_path.write_text(
        "stale-csv",
        encoding="utf-8",
    )

    paths = write_validation_reports(
        result,
        config,
    )

    assert "stale-json" not in (
        paths.json_path.read_text(
            encoding="utf-8",
        )
    )
    assert "stale-csv" not in (
        paths.csv_path.read_text(
            encoding="utf-8",
        )
    )
    assert list(
        config.reporting.output_directory.glob(
            "*.tmp"
        )
    ) == []