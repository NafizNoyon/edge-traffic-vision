from dataclasses import replace
from pathlib import Path

import pytest

from edge_traffic_vision.data.validator import ValidationSettings
from edge_traffic_vision.data.yolo import validate_label_file


def _settings() -> ValidationSettings:
    return ValidationSettings(
        require_label_for_each_image=True,
        require_image_for_each_label=True,
        allow_empty_label_files=True,
        verify_image_readability=True,
        check_normalized_coordinates=True,
        check_positive_box_dimensions=True,
        check_duplicate_annotations=True,
        minimum_image_width=32,
        minimum_image_height=32,
        allowed_image_extensions=(".jpg", ".png"),
    )


def _write_label(
    tmp_path: Path,
    content: str,
) -> Path:
    path = tmp_path / "sample.txt"
    path.write_text(content, encoding="utf-8")
    return path


def test_validate_label_file_accepts_valid_annotations(
    tmp_path: Path,
) -> None:
    path = _write_label(
        tmp_path,
        "0 0.5 0.5 0.2 0.3\n"
        "2 0.2 0.3 0.1 0.1\n",
    )

    result = validate_label_file(
        path,
        _settings(),
        class_count=3,
    )

    assert result.is_valid is True
    assert result.annotation_count == 2
    assert result.error_count == 0
    assert result.issues == ()


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        ("0 0.5 0.5 0.2\n", "invalid_field_count"),
        ("car 0.5 0.5 0.2 0.3\n", "invalid_class_id"),
        ("0 center 0.5 0.2 0.3\n", "invalid_coordinate"),
    ],
)
def test_validate_label_file_reports_parse_errors(
    tmp_path: Path,
    content: str,
    expected_code: str,
) -> None:
    result = validate_label_file(
        _write_label(tmp_path, content),
        _settings(),
    )

    assert result.is_valid is False
    assert result.annotation_count == 0
    assert result.issues[0].code == expected_code
    assert result.issues[0].line_number == 1


def test_validate_label_file_reports_semantic_errors(
    tmp_path: Path,
) -> None:
    path = _write_label(
        tmp_path,
        "-1 0.5 0.5 0.0 1.2\n"
        "3 0.5 0.5 0.2 0.3\n",
    )

    result = validate_label_file(
        path,
        _settings(),
        class_count=3,
    )

    codes = {
        issue.code
        for issue in result.issues
    }

    assert "negative_class_id" in codes
    assert "class_id_out_of_range" in codes
    assert "coordinate_out_of_range" in codes
    assert "non_positive_box_dimensions" in codes


def test_validate_label_file_detects_duplicate_annotations(
    tmp_path: Path,
) -> None:
    line = "0 0.5 0.5 0.2 0.3\n"
    path = _write_label(
        tmp_path,
        line + line,
    )

    result = validate_label_file(
        path,
        _settings(),
    )

    duplicate_issues = [
        issue
        for issue in result.issues
        if issue.code == "duplicate_annotation"
    ]

    assert len(duplicate_issues) == 1
    assert duplicate_issues[0].line_number == 2


def test_validate_label_file_allows_empty_file(
    tmp_path: Path,
) -> None:
    result = validate_label_file(
        _write_label(tmp_path, ""),
        _settings(),
    )

    assert result.is_valid is True
    assert result.annotation_count == 0


def test_validate_label_file_rejects_empty_file_when_disabled(
    tmp_path: Path,
) -> None:
    settings = replace(
        _settings(),
        allow_empty_label_files=False,
    )

    result = validate_label_file(
        _write_label(tmp_path, ""),
        settings,
    )

    assert result.is_valid is False
    assert result.issues[0].code == "empty_label_file"


def test_validate_label_file_rejects_non_finite_coordinates(
    tmp_path: Path,
) -> None:
    result = validate_label_file(
        _write_label(
            tmp_path,
            "0 nan 0.5 0.2 0.3\n",
        ),
        _settings(),
    )

    assert result.annotation_count == 0
    assert result.issues[0].code == "non_finite_coordinate"


def test_validate_label_file_reports_decode_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")

    result = validate_label_file(
        path,
        _settings(),
    )

    assert result.is_valid is False
    assert result.issues[0].code == "label_decode_error"
    assert result.issues[0].line_number is None


def test_validate_label_file_rejects_missing_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing.txt"

    with pytest.raises(
        FileNotFoundError,
        match="YOLO label file not found",
    ):
        validate_label_file(
            path,
            _settings(),
        )