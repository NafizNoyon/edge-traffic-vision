from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


def _boolean(
    value: bool,
    name: str,
) -> bool:
    if not isinstance(value, bool):
        raise TypeError(
            f"'{name}' must be a boolean."
        )

    return value


def _prepare_destination(
    path: str | Path,
    *,
    overwrite: bool,
) -> Path:
    destination = Path(path)
    allow_overwrite = _boolean(
        overwrite,
        "overwrite",
    )

    if destination.exists():
        if not destination.is_file():
            raise IsADirectoryError(
                "Atomic destination must be a file path: "
                f"{destination}"
            )

        if not allow_overwrite:
            raise FileExistsError(
                "Atomic destination already exists: "
                f"{destination}"
            )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return destination


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    overwrite: bool = True,
    encoding: str = "utf-8",
) -> Path:
    """Write text through a durable same-directory temporary file."""
    if not isinstance(content, str):
        raise TypeError(
            "'content' must be a string."
        )

    if not isinstance(encoding, str) or not encoding:
        raise ValueError(
            "'encoding' must be a non-empty string."
        )

    destination = _prepare_destination(
        path,
        overwrite=overwrite,
    )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(
                temporary_file.name
            )
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(
                temporary_file.fileno()
            )

        temporary_path.replace(
            destination
        )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    return destination


def atomic_copy_file(
    source: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Copy a file through a durable same-directory temporary file."""
    source_path = Path(source)

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source file not found: {source_path}"
        )

    destination_path = _prepare_destination(
        destination,
        overwrite=overwrite,
    )

    if source_path.resolve() == destination_path.resolve():
        raise ValueError(
            "Source and destination must be different files."
        )

    with NamedTemporaryFile(
        mode="wb",
        dir=destination_path.parent,
        prefix=f".{destination_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

    try:
        shutil.copy2(
            source_path,
            temporary_path,
        )

        with temporary_path.open(
            "rb+"
        ) as copied_file:
            copied_file.flush()
            os.fsync(
                copied_file.fileno()
            )

        temporary_path.replace(
            destination_path
        )
    finally:
        temporary_path.unlink(
            missing_ok=True
        )

    return destination_path
