from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

from edge_traffic_vision.data.filesystem import atomic_write_text

if TYPE_CHECKING:
    from edge_traffic_vision.data.ingestion_engine import (
        PreparedBdd100kDatasetIngestion,
    )


BDD100K_MANIFEST_COLUMNS = (
    "split",
    "image_name",
    "source_image_path",
    "output_image_path",
    "output_label_path",
    "width",
    "height",
    "channels",
    "annotation_count",
    "class_ids",
    "source_categories",
    "image_transfer_mode",
)


@dataclass(frozen=True, slots=True)
class Bdd100kManifestRow:
    """One deterministic BDD100K ingestion manifest row."""

    split: str
    image_name: str
    source_image_path: Path
    output_image_path: Path
    output_label_path: Path
    width: int
    height: int
    channels: int
    annotation_count: int
    class_ids: tuple[int, ...]
    source_categories: tuple[str, ...]
    image_transfer_mode: str

    def as_mapping(self) -> dict[str, str | int]:
        """Return the row in CSV-compatible form."""
        return {
            "split": self.split,
            "image_name": self.image_name,
            "source_image_path": str(
                self.source_image_path
            ),
            "output_image_path": str(
                self.output_image_path
            ),
            "output_label_path": str(
                self.output_label_path
            ),
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "annotation_count": self.annotation_count,
            "class_ids": "|".join(
                str(class_id)
                for class_id in self.class_ids
            ),
            "source_categories": "|".join(
                self.source_categories
            ),
            "image_transfer_mode": (
                self.image_transfer_mode
            ),
        }


def _validate_image_transfer_mode(
    image_transfer_mode: str,
) -> None:
    """Validate the supported image transfer policy."""
    if not isinstance(
        image_transfer_mode,
        str,
    ):
        raise TypeError(
            "'image_transfer_mode' must be a string."
        )

    if image_transfer_mode != "copy":
        raise ValueError(
            "Unsupported image transfer mode: "
            f"'{image_transfer_mode}'. "
            "Expected 'copy'."
        )


def build_bdd100k_manifest_rows(
    prepared: PreparedBdd100kDatasetIngestion,
    *,
    image_transfer_mode: str = "copy",
) -> tuple[Bdd100kManifestRow, ...]:
    """Build deterministic manifest rows from prepared frames."""
    _validate_image_transfer_mode(
        image_transfer_mode
    )

    rows: list[Bdd100kManifestRow] = []

    for split in prepared.splits:
        for frame in split.frames:
            plan = frame.plan

            source_categories = tuple(
                sorted(
                    set(
                        frame.source_categories
                    )
                )
            )

            rows.append(
                Bdd100kManifestRow(
                    split=split.split,
                    image_name=plan.frame.name,
                    source_image_path=(
                        plan.source_image_path
                    ),
                    output_image_path=(
                        plan.destination_image_path
                    ),
                    output_label_path=(
                        plan.destination_label_path
                    ),
                    width=frame.width,
                    height=frame.height,
                    channels=frame.channels,
                    annotation_count=(
                        frame.annotation_count
                    ),
                    class_ids=frame.class_ids,
                    source_categories=(
                        source_categories
                    ),
                    image_transfer_mode=(
                        image_transfer_mode
                    ),
                )
            )

    if not rows:
        raise ValueError(
            "BDD100K manifest requires at least one "
            "prepared frame."
        )

    return tuple(
        rows
    )


def serialize_bdd100k_manifest(
    prepared: PreparedBdd100kDatasetIngestion,
    *,
    image_transfer_mode: str = "copy",
) -> str:
    """Serialize the prepared dataset manifest as CSV."""
    rows = build_bdd100k_manifest_rows(
        prepared,
        image_transfer_mode=image_transfer_mode,
    )

    stream = StringIO(
        newline=""
    )

    writer = csv.DictWriter(
        stream,
        fieldnames=BDD100K_MANIFEST_COLUMNS,
        lineterminator="\n",
    )

    writer.writeheader()

    for row in rows:
        writer.writerow(
            row.as_mapping()
        )

    return stream.getvalue()


def write_bdd100k_manifest(
    prepared: PreparedBdd100kDatasetIngestion,
    manifest_path: str | Path,
    *,
    image_transfer_mode: str = "copy",
    overwrite: bool = False,
) -> Path:
    """Atomically write the BDD100K ingestion manifest."""
    content = serialize_bdd100k_manifest(
        prepared,
        image_transfer_mode=image_transfer_mode,
    )

    return atomic_write_text(
        manifest_path,
        content,
        overwrite=overwrite,
        encoding="utf-8",
    )
