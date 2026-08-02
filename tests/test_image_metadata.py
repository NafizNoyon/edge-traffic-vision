from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_traffic_vision.data.images import read_image_metadata


def _write_image(
    path: Path,
    image: np.ndarray,
) -> None:
    """Encode and write an image while supporting Unicode paths."""
    success, encoded = cv2.imencode(
        path.suffix,
        image,
    )

    if not success:
        raise RuntimeError(
            f"Failed to encode test image: {path}"
        )

    encoded.tofile(str(path))


def test_read_image_metadata_returns_color_dimensions(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "color.png"
    image = np.zeros(
        (48, 96, 3),
        dtype=np.uint8,
    )
    _write_image(image_path, image)

    metadata = read_image_metadata(image_path)

    assert metadata.path == image_path
    assert metadata.width == 96
    assert metadata.height == 48
    assert metadata.channels == 3


def test_read_image_metadata_returns_grayscale_dimensions(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "grayscale.png"
    image = np.zeros(
        (40, 72),
        dtype=np.uint8,
    )
    _write_image(image_path, image)

    metadata = read_image_metadata(image_path)

    assert metadata.width == 72
    assert metadata.height == 40
    assert metadata.channels == 1


def test_read_image_metadata_supports_unicode_path(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "ট্রাফিক_ছবি.png"
    image = np.zeros(
        (32, 64, 3),
        dtype=np.uint8,
    )
    _write_image(image_path, image)

    metadata = read_image_metadata(image_path)

    assert metadata.path == image_path
    assert metadata.width == 64
    assert metadata.height == 32
    assert metadata.channels == 3


def test_read_image_metadata_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.png"

    with pytest.raises(
        FileNotFoundError,
        match="Dataset image not found",
    ):
        read_image_metadata(missing_path)


def test_read_image_metadata_rejects_corrupted_image(
    tmp_path: Path,
) -> None:
    corrupted_path = tmp_path / "corrupted.png"
    corrupted_path.write_bytes(
        b"not-a-valid-image"
    )

    with pytest.raises(
        ValueError,
        match="could not be decoded or is corrupted",
    ):
        read_image_metadata(corrupted_path)
