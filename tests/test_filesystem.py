from __future__ import annotations

import os
from pathlib import Path

import pytest

from edge_traffic_vision.data.filesystem import (
    atomic_copy_file,
    atomic_write_text,
)


def _temporary_files(root: Path) -> list[Path]:
    """Return temporary files left below the test root."""
    return list(root.rglob("*.tmp"))


def test_atomic_write_text_creates_parent_directories(
    tmp_path: Path,
) -> None:
    destination = (
        tmp_path
        / "nested"
        / "reports"
        / "result.txt"
    )

    result = atomic_write_text(
        destination,
        "first\n",
        overwrite=False,
    )

    assert result == destination
    assert destination.read_text(
        encoding="utf-8"
    ) == "first\n"
    assert _temporary_files(tmp_path) == []


def test_atomic_write_text_overwrites_existing_file(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "result.txt"
    destination.write_text(
        "stale\n",
        encoding="utf-8",
    )

    atomic_write_text(
        destination,
        "current\n",
        overwrite=True,
    )

    assert destination.read_text(
        encoding="utf-8"
    ) == "current\n"
    assert _temporary_files(tmp_path) == []


def test_atomic_write_text_rejects_existing_file(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "result.txt"
    destination.write_text(
        "original\n",
        encoding="utf-8",
    )

    with pytest.raises(
        FileExistsError,
        match="already exists",
    ):
        atomic_write_text(
            destination,
            "replacement\n",
            overwrite=False,
        )

    assert destination.read_text(
        encoding="utf-8"
    ) == "original\n"


def test_atomic_write_text_cleans_up_after_fsync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "result.txt"

    def fail_fsync(file_descriptor: int) -> None:
        del file_descriptor
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(
        os,
        "fsync",
        fail_fsync,
    )

    with pytest.raises(
        OSError,
        match="simulated fsync failure",
    ):
        atomic_write_text(
            destination,
            "content\n",
        )

    assert not destination.exists()
    assert _temporary_files(tmp_path) == []


def test_atomic_copy_file_creates_parent_directories(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    destination = (
        tmp_path
        / "nested"
        / "images"
        / "destination.bin"
    )
    source.write_bytes(
        b"edge-traffic-data"
    )

    result = atomic_copy_file(
        source,
        destination,
    )

    assert result == destination
    assert destination.read_bytes() == (
        b"edge-traffic-data"
    )
    assert _temporary_files(tmp_path) == []


def test_atomic_copy_file_overwrites_existing_file(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "destination.bin"

    source.write_bytes(b"new-data")
    destination.write_bytes(b"stale-data")

    atomic_copy_file(
        source,
        destination,
        overwrite=True,
    )

    assert destination.read_bytes() == b"new-data"
    assert _temporary_files(tmp_path) == []


def test_atomic_copy_file_rejects_existing_file(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "destination.bin"

    source.write_bytes(b"new-data")
    destination.write_bytes(b"original-data")

    with pytest.raises(
        FileExistsError,
        match="already exists",
    ):
        atomic_copy_file(
            source,
            destination,
            overwrite=False,
        )

    assert destination.read_bytes() == (
        b"original-data"
    )


def test_atomic_copy_file_rejects_missing_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "missing.bin"
    destination = tmp_path / "destination.bin"

    with pytest.raises(
        FileNotFoundError,
        match="Source file not found",
    ):
        atomic_copy_file(
            source,
            destination,
        )


def test_atomic_copy_file_rejects_same_source_and_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")

    with pytest.raises(
        ValueError,
        match="must be different files",
    ):
        atomic_copy_file(
            source,
            source,
            overwrite=True,
        )

    assert source.read_bytes() == b"data"


def test_atomic_write_text_rejects_directory_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "directory"
    destination.mkdir()

    with pytest.raises(
        IsADirectoryError,
        match="must be a file path",
    ):
        atomic_write_text(
            destination,
            "content\n",
        )


def test_atomic_copy_file_rejects_directory_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "directory"

    source.write_bytes(b"data")
    destination.mkdir()

    with pytest.raises(
        IsADirectoryError,
        match="must be a file path",
    ):
        atomic_copy_file(
            source,
            destination,
            overwrite=True,
        )


@pytest.mark.parametrize(
    "invalid_overwrite",
    [
        1,
        "yes",
    ],
)
def test_atomic_write_text_rejects_invalid_overwrite(
    tmp_path: Path,
    invalid_overwrite: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="'overwrite' must be a boolean",
    ):
        atomic_write_text(
            tmp_path / "result.txt",
            "content\n",
            overwrite=invalid_overwrite,  # type: ignore[arg-type]
        )


def test_atomic_copy_file_rejects_invalid_overwrite(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")

    with pytest.raises(
        TypeError,
        match="'overwrite' must be a boolean",
    ):
        atomic_copy_file(
            source,
            tmp_path / "destination.bin",
            overwrite="yes",  # type: ignore[arg-type]
        )


def test_atomic_write_text_rejects_non_string_content(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        TypeError,
        match="'content' must be a string",
    ):
        atomic_write_text(
            tmp_path / "result.txt",
            b"content",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_encoding",
    [
        "",
        123,
    ],
)
def test_atomic_write_text_rejects_invalid_encoding(
    tmp_path: Path,
    invalid_encoding: object,
) -> None:
    with pytest.raises(
        ValueError,
        match="'encoding' must be a non-empty string",
    ):
        atomic_write_text(
            tmp_path / "result.txt",
            "content\n",
            encoding=invalid_encoding,  # type: ignore[arg-type]
        )


def test_atomic_copy_file_cleans_up_after_copy_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "destination.bin"
    source.write_bytes(b"source-data")

    def fail_copy(
        source_path: Path,
        destination_path: Path,
    ) -> None:
        del source_path
        del destination_path
        raise OSError("simulated copy failure")

    monkeypatch.setattr(
        "edge_traffic_vision.data.filesystem.shutil.copy2",
        fail_copy,
    )

    with pytest.raises(
        OSError,
        match="simulated copy failure",
    ):
        atomic_copy_file(
            source,
            destination,
        )

    assert not destination.exists()
    assert _temporary_files(tmp_path) == []
