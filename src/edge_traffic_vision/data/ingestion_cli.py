from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from edge_traffic_vision.data.ingestion_workflow import (
    Bdd100kIngestionRunResult,
    run_bdd100k_ingestion,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the BDD100K ingestion CLI parser."""
    parser = argparse.ArgumentParser(
        prog="edge-traffic-ingest",
        description=(
            "Prepare and ingest BDD100K detection data "
            "into a deterministic YOLO dataset."
        ),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/dataset_ingestion.yaml"
        ),
        help=(
            "Path to the dataset ingestion YAML config."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Load, select, convert, and preflight "
            "without writing outputs."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Override the config and replace existing "
            "dataset outputs transactionally."
        ),
    )

    return parser


def _print_summary(
    result: Bdd100kIngestionRunResult,
) -> None:
    """Print a compact ingestion summary."""
    preparation = result.preparation
    status = (
        "DRY RUN"
        if result.dry_run
        else "COMPLETED"
    )

    print(
        f"BDD100K ingestion {status}: PASS"
    )
    print(
        "Source frames: "
        f"train={preparation.train_dataset.frame_count}, "
        "validation="
        f"{preparation.validation_dataset.frame_count}"
    )
    print(
        "Selected frames: "
        f"train={len(preparation.train_selection.frames)}, "
        "validation="
        f"{len(preparation.validation_selection.frames)}"
    )
    print(
        "Selected annotations: "
        f"{result.annotation_count}"
    )

    class_text = (
        ", ".join(
            str(class_id)
            for class_id in result.class_ids
        )
        or "none"
    )

    print(
        f"Covered class IDs: {class_text}"
    )
    print(
        f"Manifest: {result.manifest_path}"
    )


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Run the BDD100K ingestion command."""
    parser = build_parser()
    args = parser.parse_args(
        argv
    )

    overwrite_override = (
        True
        if args.overwrite
        else None
    )

    try:
        result = run_bdd100k_ingestion(
            args.config,
            dry_run=args.dry_run,
            overwrite=overwrite_override,
        )
    except (
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(
            f"BDD100K ingestion failed: {error}",
            file=sys.stderr,
        )
        return 1

    _print_summary(
        result
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
