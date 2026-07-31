from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_traffic_vision.data.images import validate_image_file
from edge_traffic_vision.data.validator import ValidationSettings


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


def _write_image(
    path: Path,
    image: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    encoded_successfully, encoded_image = cv2.imencode(
        path.suffix,
        image,
    )

    assert encoded_successfully is True
    path.write_bytes(encoded_image.tobytes())


def test_validate_image_file_accepts_valid_color_image(
    tmp_path: Path,
) -> None:
    path = tmp_path / "color.png"
    image = np.zeros((64, 96, 3), dtype=np.uint8)

    _write_image(path, image)

    result = validate_image_file(
        path,
        _settings(),
    )

    assert result.is_valid is True
    assert result.width == 96
    assert result.height == 64
    assert result.channels == 3
    assert result.issues == ()


def test_validate_image_file_supports_grayscale_image(
    tmp_path: Path,
) -> None:
    path = tmp_path / "grayscale.png"
    image = np.zeros((48, 72), dtype=np.uint8)

    _write_image(path, image)

    result = validate_image_file(
        path,
        _settings(),
    )

    assert result.is_valid is True
    assert result.width == 72
    assert result.height == 48
    assert result.channels == 1


def test_validate_image_file_supports_unicode_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "শহরের_রাস্তা.png"
    image = np.zeros((40, 50, 3), dtype=np.uint8)

    _write_image(path, image)

    result = validate_image_file(
        path,
        _settings(),
    )

    assert result.is_valid is True
    assert result.path == path
    assert result.width == 50
    assert result.height == 40


def test_validate_image_file_reports_corrupted_image(
    tmp_path: Path,
) -> None:
    path = tmp_path / "corrupted.jpg"
    path.write_bytes(b"not-a-real-image")

    result = validate_image_file(
        path,
        _settings(),
    )

    assert result.is_valid is False
    assert result.width is None
    assert result.height is None
    assert result.channels is None
    assert result.issues[0].code == "unreadable_image"


def test_validate_image_file_reports_small_dimensions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "small.png"
    image = np.zeros((20, 16, 3), dtype=np.uint8)

    _write_image(path, image)

    result = validate_image_file(
        path,
        _settings(),
    )

    issue_codes = {
        issue.code
        for issue in result.issues
    }

    assert result.is_valid is False
    assert result.width == 16
    assert result.height == 20
    assert issue_codes == {
        "image_width_below_minimum",
        "image_height_below_minimum",
    }


def test_validate_image_file_skips_decoding_when_disabled(
    tmp_path: Path,
) -> None:
    path = tmp_path / "unreadable.jpg"
    path.write_bytes(b"invalid-image-content")

    settings = replace(
        _settings(),
        verify_image_readability=False,
    )

    result = validate_image_file(
        path,
        settings,
    )

    assert result.is_valid is True
    assert result.width is None
    assert result.height is None
    assert result.channels is None
    assert result.issues == ()


def test_validate_image_file_rejects_missing_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing.png"

    with pytest.raises(
        FileNotFoundError,
        match="Dataset image not found",
    ):
        validate_image_file(
            path,
            _settings(),
        )