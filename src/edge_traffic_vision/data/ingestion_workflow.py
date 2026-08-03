from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from edge_traffic_vision.data.bdd100k import (
    Bdd100kDetectionDataset,
    Bdd100kDetectionFrame,
    load_detection_annotations,
)
from edge_traffic_vision.data.bdd100k_balanced_selection import (
    Bdd100kBalancedFrameSelection,
    select_bdd100k_frames_balanced,
)
from edge_traffic_vision.data.bdd100k_selection import (
    Bdd100kFrameSelection,
    select_bdd100k_frames,
)
from edge_traffic_vision.data.class_schema import (
    ClassSchema,
    load_class_schema,
)
from edge_traffic_vision.data.ingestion_config import (
    DatasetIngestionConfig,
    load_config,
)
from edge_traffic_vision.data.ingestion_engine import (
    Bdd100kDatasetExecutionResult,
    Bdd100kDestinationPreflight,
    PreparedBdd100kDatasetIngestion,
    execute_bdd100k_dataset,
    preflight_bdd100k_destinations,
    preflight_bdd100k_manifest_destination,
    prepare_bdd100k_dataset,
)
from edge_traffic_vision.data.ingestion_manifest import (
    serialize_bdd100k_manifest,
)
from edge_traffic_vision.data.ingestion_planning import (
    plan_bdd100k_frames,
)

Bdd100kSelectionResult = (
    Bdd100kFrameSelection
    | Bdd100kBalancedFrameSelection
)


@dataclass(frozen=True, slots=True)
class PreparedBdd100kIngestionRun:
    """Fully prepared and preflighted BDD100K ingestion run."""

    config_path: Path
    config: DatasetIngestionConfig
    schema: ClassSchema
    train_dataset: Bdd100kDetectionDataset
    validation_dataset: Bdd100kDetectionDataset
    train_selection: Bdd100kSelectionResult
    validation_selection: Bdd100kSelectionResult
    prepared_dataset: PreparedBdd100kDatasetIngestion
    destination_preflight: Bdd100kDestinationPreflight
    manifest_path: Path
    overwrite: bool

    @property
    def source_frame_count(self) -> int:
        """Return total source frames loaded from annotations."""
        return (
            self.train_dataset.frame_count
            + self.validation_dataset.frame_count
        )

    @property
    def selected_frame_count(self) -> int:
        """Return total selected frames."""
        return self.prepared_dataset.frame_count

    @property
    def annotation_count(self) -> int:
        """Return total selected annotations."""
        return self.prepared_dataset.annotation_count

    @property
    def class_ids(self) -> tuple[int, ...]:
        """Return sorted covered class identifiers."""
        return self.prepared_dataset.class_ids


@dataclass(frozen=True, slots=True)
class Bdd100kIngestionRunResult:
    """Result returned by the complete ingestion workflow."""

    preparation: PreparedBdd100kIngestionRun
    dry_run: bool
    execution: Bdd100kDatasetExecutionResult | None

    @property
    def frame_count(self) -> int:
        """Return the selected frame count."""
        return self.preparation.selected_frame_count

    @property
    def annotation_count(self) -> int:
        """Return the selected annotation count."""
        return self.preparation.annotation_count

    @property
    def class_ids(self) -> tuple[int, ...]:
        """Return the covered class identifiers."""
        return self.preparation.class_ids

    @property
    def manifest_path(self) -> Path:
        """Return the configured manifest destination."""
        return self.preparation.manifest_path


def _validate_schema_compatibility(
    config: DatasetIngestionConfig,
    schema: ClassSchema,
) -> None:
    """Validate agreement between ingestion config and schema."""
    if schema.dataset != config.source.dataset:
        raise ValueError(
            "Class schema dataset does not match "
            "the ingestion source dataset: "
            f"'{schema.dataset}' != "
            f"'{config.source.dataset}'."
        )

    if schema.class_count != config.schema.class_count:
        raise ValueError(
            "Class schema count does not match "
            "the ingestion configuration: "
            f"{schema.class_count} != "
            f"{config.schema.class_count}."
        )

    if (
        schema.policy.unknown_category
        != config.schema.unknown_category
    ):
        raise ValueError(
            "Unknown-category policy does not match "
            "between schema and ingestion config."
        )


def _resolve_overwrite(
    config: DatasetIngestionConfig,
    overwrite: bool | None,
) -> bool:
    """Resolve an optional overwrite policy override."""
    if overwrite is None:
        return config.policy.overwrite_existing

    if not isinstance(overwrite, bool):
        raise TypeError(
            "'overwrite' must be a boolean or None."
        )

    return overwrite


def _select_bdd100k_frames_for_config(
    frames: tuple[Bdd100kDetectionFrame, ...],
    schema: ClassSchema,
    config: DatasetIngestionConfig,
    *,
    limit: int,
) -> Bdd100kSelectionResult:
    """Select frames using the configured deterministic strategy."""
    if (
        config.selection.strategy
        == "class_coverage_then_seeded_random"
    ):
        return select_bdd100k_frames(
            frames,
            schema,
            limit=limit,
            random_seed=config.selection.random_seed,
            require_all_classes=(
                config.selection.require_all_classes
            ),
        )

    if (
        config.selection.strategy
        == "annotation_balanced_then_seeded_random"
    ):
        target = (
            config.selection.minimum_annotations_per_class
        )

        if target is None:
            raise ValueError(
                "Balanced selection requires a minimum "
                "annotation target."
            )

        return select_bdd100k_frames_balanced(
            frames,
            schema,
            limit=limit,
            random_seed=config.selection.random_seed,
            minimum_annotations_per_class=target,
            require_all_classes=(
                config.selection.require_all_classes
            ),
            require_minimum_annotations=(
                config.selection.require_minimum_annotations
            ),
        )

    raise ValueError(
        "Unsupported BDD100K selection strategy: "
        f'{config.selection.strategy!r}'
    )


def prepare_bdd100k_ingestion(
    config_path: str | Path,
    *,
    overwrite: bool | None = None,
) -> PreparedBdd100kIngestionRun:
    """Load, select, convert, and preflight a BDD100K run."""
    resolved_config_path = Path(
        config_path
    ).resolve()

    config = load_config(
        resolved_config_path
    )
    schema = load_class_schema(
        config.schema.path
    )

    _validate_schema_compatibility(
        config,
        schema,
    )

    if not config.selection.preserve_source_splits:
        raise ValueError(
            "BDD100K ingestion requires "
            "'preserve_source_splits' to be enabled."
        )

    if not config.policy.verify_source_files:
        raise ValueError(
            "BDD100K ingestion requires "
            "'verify_source_files' to be enabled."
        )

    if not config.policy.deterministic_selection:
        raise ValueError(
            "BDD100K ingestion requires "
            "'deterministic_selection' to be enabled."
        )

    resolved_overwrite = _resolve_overwrite(
        config,
        overwrite,
    )

    train_dataset = load_detection_annotations(
        config.source.train_annotations_file
    )
    validation_dataset = load_detection_annotations(
        config.source.validation_annotations_file
    )

    train_selection = _select_bdd100k_frames_for_config(
        train_dataset.frames,
        schema,
        config,
        limit=config.selection.train_image_limit,
    )

    validation_selection = _select_bdd100k_frames_for_config(
        validation_dataset.frames,
        schema,
        config,
        limit=config.selection.validation_image_limit,
    )

    train_plans = plan_bdd100k_frames(
        train_selection.frames,
        split="train",
        source_images_directory=(
            config.source.train_images_directory
        ),
        images_root=config.output.images_root,
        labels_root=config.output.labels_root,
    )

    validation_plans = plan_bdd100k_frames(
        validation_selection.frames,
        split="val",
        source_images_directory=(
            config.source.validation_images_directory
        ),
        images_root=config.output.images_root,
        labels_root=config.output.labels_root,
    )

    prepared_dataset = prepare_bdd100k_dataset(
        train_plans,
        validation_plans,
        schema,
    )

    destination_preflight = (
        preflight_bdd100k_destinations(
            prepared_dataset,
            overwrite=resolved_overwrite,
        )
    )

    manifest_path = (
        preflight_bdd100k_manifest_destination(
            prepared_dataset,
            destination_preflight,
            config.output.manifest_path,
            overwrite=resolved_overwrite,
        )
    )

    serialize_bdd100k_manifest(
        prepared_dataset,
        image_transfer_mode=(
            config.policy.image_transfer_mode
        ),
    )

    return PreparedBdd100kIngestionRun(
        config_path=resolved_config_path,
        config=config,
        schema=schema,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_selection=train_selection,
        validation_selection=validation_selection,
        prepared_dataset=prepared_dataset,
        destination_preflight=destination_preflight,
        manifest_path=manifest_path,
        overwrite=resolved_overwrite,
    )


def run_bdd100k_ingestion(
    config_path: str | Path,
    *,
    dry_run: bool = False,
    overwrite: bool | None = None,
) -> Bdd100kIngestionRunResult:
    """Run the complete BDD100K ingestion workflow."""
    if not isinstance(dry_run, bool):
        raise TypeError(
            "'dry_run' must be a boolean."
        )

    preparation = prepare_bdd100k_ingestion(
        config_path,
        overwrite=overwrite,
    )

    if dry_run:
        return Bdd100kIngestionRunResult(
            preparation=preparation,
            dry_run=True,
            execution=None,
        )

    execution = execute_bdd100k_dataset(
        preparation.prepared_dataset,
        overwrite=preparation.overwrite,
        manifest_path=preparation.manifest_path,
        image_transfer_mode=(
            preparation.config.policy.image_transfer_mode
        ),
    )

    return Bdd100kIngestionRunResult(
        preparation=preparation,
        dry_run=False,
        execution=execution,
    )
