from __future__ import annotations

import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from edge_traffic_vision.data.bdd100k_yolo import (
    ConvertedYoloAnnotation,
    convert_bdd100k_frame,
    serialize_yolo_annotations,
)
from edge_traffic_vision.data.class_schema import ClassSchema
from edge_traffic_vision.data.filesystem import (
    atomic_copy_file,
    atomic_write_text,
)
from edge_traffic_vision.data.images import read_image_metadata
from edge_traffic_vision.data.ingestion_manifest import (
    serialize_bdd100k_manifest,
)
from edge_traffic_vision.data.ingestion_planning import (
    Bdd100kFrameIngestionPlan,
)
from edge_traffic_vision.data.yolo import YoloAnnotation


@dataclass(frozen=True, slots=True)
class PreparedBdd100kFrameIngestion:
    """Prepared output data for one BDD100K frame."""

    plan: Bdd100kFrameIngestionPlan
    width: int
    height: int
    channels: int
    converted_annotations: tuple[
        ConvertedYoloAnnotation,
        ...,
    ]
    label_content: str

    @property
    def annotation_count(self) -> int:
        """Return the number of converted annotations."""
        return len(self.converted_annotations)

    @property
    def annotations(self) -> tuple[YoloAnnotation, ...]:
        """Return canonical YOLO annotations."""
        return tuple(
            converted.annotation
            for converted in self.converted_annotations
        )

    @property
    def class_ids(self) -> tuple[int, ...]:
        """Return sorted unique canonical class identifiers."""
        return tuple(
            sorted(
                {
                    annotation.class_id
                    for annotation in self.annotations
                }
            )
        )

    @property
    def source_categories(self) -> tuple[str, ...]:
        """Return source categories in annotation order."""
        return tuple(
            converted.source_category
            for converted in self.converted_annotations
        )


def prepare_bdd100k_frame(
    plan: Bdd100kFrameIngestionPlan,
    schema: ClassSchema,
    *,
    precision: int = 6,
) -> PreparedBdd100kFrameIngestion:
    """Read and convert one planned BDD100K frame."""
    metadata = read_image_metadata(
        plan.source_image_path
    )

    converted_annotations = convert_bdd100k_frame(
        plan.frame,
        schema,
        image_width=metadata.width,
        image_height=metadata.height,
    )

    annotations = tuple(
        converted.annotation
        for converted in converted_annotations
    )

    label_content = serialize_yolo_annotations(
        annotations,
        precision=precision,
    )

    return PreparedBdd100kFrameIngestion(
        plan=plan,
        width=metadata.width,
        height=metadata.height,
        channels=metadata.channels,
        converted_annotations=converted_annotations,
        label_content=label_content,
    )

@dataclass(frozen=True, slots=True)
class PreparedBdd100kSplitIngestion:
    """Prepared output data for one complete dataset split."""

    split: str
    frames: tuple[
        PreparedBdd100kFrameIngestion,
        ...,
    ]

    @property
    def frame_count(self) -> int:
        """Return the number of prepared frames."""
        return len(self.frames)

    @property
    def annotation_count(self) -> int:
        """Return the total number of converted annotations."""
        return sum(
            frame.annotation_count
            for frame in self.frames
        )

    @property
    def class_ids(self) -> tuple[int, ...]:
        """Return sorted unique classes across the split."""
        return tuple(
            sorted(
                {
                    class_id
                    for frame in self.frames
                    for class_id in frame.class_ids
                }
            )
        )


def prepare_bdd100k_split(
    plans: Iterable[Bdd100kFrameIngestionPlan],
    schema: ClassSchema,
    *,
    precision: int = 6,
) -> PreparedBdd100kSplitIngestion:
    """Prepare every planned frame before writing any outputs."""
    plan_items = tuple(plans)

    if not plan_items:
        raise ValueError(
            "A BDD100K split must contain at least one frame plan."
        )

    split = plan_items[0].split

    for plan in plan_items:
        if plan.split != split:
            raise ValueError(
                "All frame plans must belong to the same split."
            )

    prepared_frames = tuple(
        prepare_bdd100k_frame(
            plan,
            schema,
            precision=precision,
        )
        for plan in plan_items
    )

    return PreparedBdd100kSplitIngestion(
        split=split,
        frames=prepared_frames,
    )

@dataclass(frozen=True, slots=True)
class PreparedBdd100kDatasetIngestion:
    """Prepared output data for the complete BDD100K dataset."""

    train: PreparedBdd100kSplitIngestion
    validation: PreparedBdd100kSplitIngestion

    @property
    def splits(
        self,
    ) -> tuple[
        PreparedBdd100kSplitIngestion,
        ...,
    ]:
        """Return prepared splits in deterministic order."""
        return (
            self.train,
            self.validation,
        )

    @property
    def frame_count(self) -> int:
        """Return the total number of prepared frames."""
        return sum(
            split.frame_count
            for split in self.splits
        )

    @property
    def annotation_count(self) -> int:
        """Return the total number of converted annotations."""
        return sum(
            split.annotation_count
            for split in self.splits
        )

    @property
    def class_ids(self) -> tuple[int, ...]:
        """Return sorted unique classes across all splits."""
        return tuple(
            sorted(
                {
                    class_id
                    for split in self.splits
                    for class_id in split.class_ids
                }
            )
        )


def prepare_bdd100k_dataset(
    train_plans: Iterable[Bdd100kFrameIngestionPlan],
    validation_plans: Iterable[Bdd100kFrameIngestionPlan],
    schema: ClassSchema,
    *,
    precision: int = 6,
) -> PreparedBdd100kDatasetIngestion:
    """Prepare train and validation splits before writing outputs."""
    train_plan_items = tuple(
        train_plans
    )
    validation_plan_items = tuple(
        validation_plans
    )

    if any(
        plan.split != "train"
        for plan in train_plan_items
    ):
        raise ValueError(
            "All train plans must belong to the 'train' split."
        )

    if any(
        plan.split != "val"
        for plan in validation_plan_items
    ):
        raise ValueError(
            "All validation plans must belong to the 'val' split."
        )

    prepared_train = prepare_bdd100k_split(
        train_plan_items,
        schema,
        precision=precision,
    )

    prepared_validation = prepare_bdd100k_split(
        validation_plan_items,
        schema,
        precision=precision,
    )

    return PreparedBdd100kDatasetIngestion(
        train=prepared_train,
        validation=prepared_validation,
    )

@dataclass(frozen=True, slots=True)
class Bdd100kDestinationPreflight:
    """Preflight result for all planned dataset destinations."""

    destinations: tuple[Path, ...]
    existing_destinations: tuple[Path, ...]

    @property
    def destination_count(self) -> int:
        """Return the total number of output destinations."""
        return len(self.destinations)

    @property
    def existing_count(self) -> int:
        """Return the number of destinations already present."""
        return len(self.existing_destinations)


def _destination_key(path: Path) -> str:
    """Return a cross-platform case-insensitive path key."""
    return (
        path.resolve()
        .as_posix()
        .casefold()
    )


def _validate_destination_parent(
    destination: Path,
) -> None:
    """Reject an existing non-directory parent component."""
    for parent in destination.parents:
        if not parent.exists():
            continue

        if not parent.is_dir():
            raise NotADirectoryError(
                "Destination parent path is not a directory: "
                f"{parent}"
            )

        break


def _validate_prepared_dataset_structure(
    prepared: PreparedBdd100kDatasetIngestion,
) -> None:
    """Validate split structure before destination preflight."""
    if not isinstance(
        prepared,
        PreparedBdd100kDatasetIngestion,
    ):
        raise TypeError(
            "'prepared' must be a "
            "PreparedBdd100kDatasetIngestion instance."
        )

    expected_splits = (
        (
            "train",
            prepared.train,
        ),
        (
            "val",
            prepared.validation,
        ),
    )

    for expected_name, split in expected_splits:
        if split.split != expected_name:
            raise ValueError(
                "Prepared split name mismatch: "
                f"expected '{expected_name}', "
                f"received '{split.split}'."
            )

        if not split.frames:
            raise ValueError(
                f"Prepared '{expected_name}' split "
                "must contain at least one frame."
            )

        for frame in split.frames:
            if frame.plan.split != expected_name:
                raise ValueError(
                    "Prepared frame plan split mismatch: "
                    f"expected '{expected_name}', "
                    f"received '{frame.plan.split}' "
                    f"for '{frame.plan.frame.name}'."
                )


def preflight_bdd100k_destinations(
    prepared: PreparedBdd100kDatasetIngestion,
    *,
    overwrite: bool = False,
) -> Bdd100kDestinationPreflight:
    """Validate all dataset sources and destinations before writing."""
    if not isinstance(overwrite, bool):
        raise TypeError(
            "'overwrite' must be a boolean."
        )

    _validate_prepared_dataset_structure(
        prepared
    )

    source_paths: list[Path] = []
    source_paths_by_key: dict[str, Path] = {}

    for split in prepared.splits:
        for frame in split.frames:
            source = frame.plan.source_image_path

            if not source.exists():
                raise FileNotFoundError(
                    "Source image file does not exist: "
                    f"{source}"
                )

            if not source.is_file():
                raise IsADirectoryError(
                    "Source image must be a file: "
                    f"{source}"
                )

            source_key = _destination_key(
                source
            )
            previous_source = (
                source_paths_by_key.get(
                    source_key
                )
            )

            if previous_source is not None:
                raise ValueError(
                    "Duplicate source image path: "
                    f"{previous_source} and {source}"
                )

            source_paths_by_key[source_key] = source
            source_paths.append(source)

    destinations: list[Path] = []
    existing_destinations: list[Path] = []
    destination_paths_by_key: dict[str, Path] = {}

    for split in prepared.splits:
        for frame in split.frames:
            frame_destinations = (
                frame.plan.destination_image_path,
                frame.plan.destination_label_path,
            )

            for destination in frame_destinations:
                key = _destination_key(
                    destination
                )

                source_collision = (
                    source_paths_by_key.get(
                        key
                    )
                )

                if source_collision is not None:
                    raise ValueError(
                        "Dataset destination collides "
                        "with a source image: "
                        f"{destination} and "
                        f"{source_collision}"
                    )

                previous_destination = (
                    destination_paths_by_key.get(
                        key
                    )
                )

                if previous_destination is not None:
                    raise ValueError(
                        "Duplicate dataset destination path: "
                        f"{previous_destination} and "
                        f"{destination}"
                    )

                destination_paths_by_key[key] = destination
                destinations.append(destination)

                if destination.exists():
                    if not destination.is_file():
                        raise IsADirectoryError(
                            "Dataset destination must be "
                            f"a file path: {destination}"
                        )

                    existing_destinations.append(
                        destination
                    )
                else:
                    _validate_destination_parent(
                        destination
                    )

    if existing_destinations and not overwrite:
        first_collision = existing_destinations[0]

        raise FileExistsError(
            f"{len(existing_destinations)} dataset "
            "destination file(s) already exist while "
            "overwrite is disabled. First collision: "
            f"{first_collision}"
        )

    return Bdd100kDestinationPreflight(
        destinations=tuple(
            destinations
        ),
        existing_destinations=tuple(
            existing_destinations
        ),
    )


@dataclass(frozen=True, slots=True)
class Bdd100kDatasetExecutionResult:
    """Result of writing one prepared BDD100K dataset."""

    image_paths: tuple[Path, ...]
    label_paths: tuple[Path, ...]
    overwritten_destinations: tuple[Path, ...]
    annotation_count: int
    manifest_path: Path | None = None

    @property
    def frame_count(self) -> int:
        """Return the number of written image-label pairs."""
        return len(self.image_paths)

    @property
    def destination_count(self) -> int:
        """Return the total number of written destinations."""
        return (
            len(self.image_paths)
            + len(self.label_paths)
        )

    @property
    def overwritten_count(self) -> int:
        """Return the number of replaced existing files."""
        return len(
            self.overwritten_destinations
        )


def _missing_destination_directories(
    destinations: Iterable[Path],
) -> tuple[Path, ...]:
    """Return parent directories absent before execution."""
    missing: set[Path] = set()

    for destination in destinations:
        parent = destination.parent

        while not parent.exists():
            missing.add(parent)
            parent = parent.parent

    return tuple(
        sorted(
            missing,
            key=lambda item: len(item.parts),
            reverse=True,
        )
    )


def _remove_empty_directories(
    directories: Iterable[Path],
) -> None:
    """Remove transaction-created directories when empty."""
    for directory in directories:
        try:
            directory.rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            continue


def _restore_written_destinations(
    written_destinations: Iterable[Path],
    backups: dict[Path, Path],
) -> tuple[str, ...]:
    """Restore overwritten files and remove new files."""
    rollback_errors: list[str] = []

    for destination in reversed(
        tuple(written_destinations)
    ):
        backup = backups.get(
            destination
        )

        try:
            if backup is None:
                destination.unlink(
                    missing_ok=True
                )
            else:
                atomic_copy_file(
                    backup,
                    destination,
                    overwrite=True,
                )
        except OSError as error:
            rollback_errors.append(
                f"{destination}: {error}"
            )

    return tuple(
        rollback_errors
    )


def preflight_bdd100k_manifest_destination(
    prepared: PreparedBdd100kDatasetIngestion,
    preflight: Bdd100kDestinationPreflight,
    manifest_path: str | Path,
    *,
    overwrite: bool,
) -> Path:
    """Validate the manifest destination before writing."""
    destination = Path(
        manifest_path
    )

    if destination.suffix.lower() != ".csv":
        raise ValueError(
            "BDD100K manifest path must use the "
            f"'.csv' extension: {destination}"
        )

    destination_key = _destination_key(
        destination
    )

    for split in prepared.splits:
        for frame in split.frames:
            source = frame.plan.source_image_path

            if (
                _destination_key(source)
                == destination_key
            ):
                raise ValueError(
                    "Manifest destination collides "
                    f"with a source image: {destination}"
                )

    for output_destination in preflight.destinations:
        if (
            _destination_key(
                output_destination
            )
            == destination_key
        ):
            raise ValueError(
                "Manifest destination collides "
                "with a dataset output: "
                f"{destination}"
            )

    if destination.exists():
        if not destination.is_file():
            raise IsADirectoryError(
                "Manifest destination must be "
                f"a file path: {destination}"
            )

        if not overwrite:
            raise FileExistsError(
                "Manifest destination already exists "
                "while overwrite is disabled: "
                f"{destination}"
            )
    else:
        _validate_destination_parent(
            destination
        )

    return destination


def execute_bdd100k_dataset(
    prepared: PreparedBdd100kDatasetIngestion,
    *,
    overwrite: bool = False,
    manifest_path: str | Path | None = None,
    image_transfer_mode: str = "copy",
) -> Bdd100kDatasetExecutionResult:
    """Write prepared dataset outputs in one transaction."""
    preflight = preflight_bdd100k_destinations(
        prepared,
        overwrite=overwrite,
    )

    manifest_destination: Path | None = None
    manifest_content: str | None = None

    if manifest_path is not None:
        manifest_destination = (
            preflight_bdd100k_manifest_destination(
                prepared,
                preflight,
                manifest_path,
                overwrite=overwrite,
            )
        )

        manifest_content = (
            serialize_bdd100k_manifest(
                prepared,
                image_transfer_mode=(
                    image_transfer_mode
                ),
            )
        )

    transaction_destinations = list(
        preflight.destinations
    )

    if manifest_destination is not None:
        transaction_destinations.append(
            manifest_destination
        )

    existing_destinations = list(
        preflight.existing_destinations
    )

    if (
        manifest_destination is not None
        and manifest_destination.exists()
    ):
        existing_destinations.append(
            manifest_destination
        )

    created_directories = (
        _missing_destination_directories(
            transaction_destinations
        )
    )

    written_destinations: list[Path] = []
    image_paths: list[Path] = []
    label_paths: list[Path] = []

    with TemporaryDirectory(
        prefix="edge-traffic-ingestion-backup-"
    ) as backup_directory:
        backup_root = Path(
            backup_directory
        )
        backups: dict[Path, Path] = {}

        for index, destination in enumerate(
            existing_destinations
        ):
            backup_path = (
                backup_root
                / f"{index:08d}.backup"
            )

            shutil.copy2(
                destination,
                backup_path,
            )
            backups[destination] = backup_path

        try:
            for split in prepared.splits:
                for frame in split.frames:
                    plan = frame.plan

                    written_destinations.append(
                        plan.destination_image_path
                    )

                    atomic_copy_file(
                        plan.source_image_path,
                        plan.destination_image_path,
                        overwrite=overwrite,
                    )

                    image_paths.append(
                        plan.destination_image_path
                    )

                    written_destinations.append(
                        plan.destination_label_path
                    )

                    atomic_write_text(
                        plan.destination_label_path,
                        frame.label_content,
                        overwrite=overwrite,
                    )

                    label_paths.append(
                        plan.destination_label_path
                    )

            if (
                manifest_destination is not None
                and manifest_content is not None
            ):
                written_destinations.append(
                    manifest_destination
                )

                atomic_write_text(
                    manifest_destination,
                    manifest_content,
                    overwrite=overwrite,
                    encoding="utf-8",
                )

        except Exception as execution_error:
            rollback_errors = (
                _restore_written_destinations(
                    written_destinations,
                    backups,
                )
            )

            _remove_empty_directories(
                created_directories
            )

            if rollback_errors:
                details = "; ".join(
                    rollback_errors
                )

                raise RuntimeError(
                    "BDD100K ingestion failed and rollback "
                    f"was incomplete: {details}"
                ) from execution_error

            raise

    return Bdd100kDatasetExecutionResult(
        image_paths=tuple(
            image_paths
        ),
        label_paths=tuple(
            label_paths
        ),
        overwritten_destinations=tuple(
            existing_destinations
        ),
        annotation_count=(
            prepared.annotation_count
        ),
        manifest_path=manifest_destination,
    )
