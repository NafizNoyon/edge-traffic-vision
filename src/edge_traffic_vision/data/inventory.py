from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from edge_traffic_vision.data.validator import DatasetValidationConfig


@dataclass(frozen=True, slots=True)
class DatasetInventory:
    """Discovered dataset files and image-label pairing results."""

    images: tuple[Path, ...]
    labels: tuple[Path, ...]
    matched_keys: tuple[str, ...]
    missing_label_keys: tuple[str, ...]
    orphan_label_keys: tuple[str, ...]
    duplicate_image_keys: tuple[str, ...]
    duplicate_label_keys: tuple[str, ...]

    @property
    def image_count(self) -> int:
        """Return the number of discovered images."""
        return len(self.images)

    @property
    def label_count(self) -> int:
        """Return the number of discovered label files."""
        return len(self.labels)

    @property
    def matched_count(self) -> int:
        """Return the number of matched image-label pairs."""
        return len(self.matched_keys)


def discover_files(
    directory: Path,
    extensions: tuple[str, ...],
) -> tuple[Path, ...]:
    """Recursively discover files with allowed extensions."""
    if not directory.is_dir():
        raise NotADirectoryError(
            f"Dataset directory not found: {directory}"
        )

    normalized_extensions = {
        extension.casefold()
        for extension in extensions
    }

    files = (
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in normalized_extensions
    )

    return tuple(
        sorted(
            files,
            key=lambda path: path.as_posix().casefold(),
        )
    )


def _relative_stem_key(
    path: Path,
    root: Path,
) -> str:
    """Create a case-insensitive relative key without the suffix."""
    return (
        path.relative_to(root)
        .with_suffix("")
        .as_posix()
        .casefold()
    )


def _index_files(
    files: tuple[Path, ...],
    root: Path,
) -> dict[str, tuple[Path, ...]]:
    """Group files by their relative filename stem."""
    grouped: defaultdict[str, list[Path]] = defaultdict(list)

    for path in files:
        grouped[_relative_stem_key(path, root)].append(path)

    return {
        key: tuple(paths)
        for key, paths in grouped.items()
    }


def _duplicate_keys(
    index: dict[str, tuple[Path, ...]],
) -> tuple[str, ...]:
    """Return keys associated with multiple files."""
    return tuple(
        sorted(
            key
            for key, paths in index.items()
            if len(paths) > 1
        )
    )


def build_inventory(
    config: DatasetValidationConfig,
) -> DatasetInventory:
    """Discover dataset files and calculate pairing status."""
    images = discover_files(
        config.dataset.images_directory,
        config.validation.allowed_image_extensions,
    )
    labels = discover_files(
        config.dataset.labels_directory,
        (".txt",),
    )

    image_index = _index_files(
        images,
        config.dataset.images_directory,
    )
    label_index = _index_files(
        labels,
        config.dataset.labels_directory,
    )

    image_keys = set(image_index)
    label_keys = set(label_index)

    return DatasetInventory(
        images=images,
        labels=labels,
        matched_keys=tuple(
            sorted(image_keys & label_keys)
        ),
        missing_label_keys=tuple(
            sorted(image_keys - label_keys)
        ),
        orphan_label_keys=tuple(
            sorted(label_keys - image_keys)
        ),
        duplicate_image_keys=_duplicate_keys(image_index),
        duplicate_label_keys=_duplicate_keys(label_index),
    )