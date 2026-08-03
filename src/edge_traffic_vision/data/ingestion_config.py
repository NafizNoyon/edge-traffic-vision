from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SUPPORTED_DATASETS = frozenset({"bdd100k"})
SUPPORTED_TASKS = frozenset({"object_detection"})
SUPPORTED_SOURCE_FORMATS = frozenset({"bdd100k_json"})
SUPPORTED_SELECTION_MODES = frozenset({"pilot"})
SUPPORTED_SELECTION_STRATEGIES = frozenset(
    {
        "annotation_balanced_then_seeded_random",
        "class_coverage_then_seeded_random",
    }
)
SUPPORTED_UNKNOWN_CATEGORY_POLICIES = frozenset({"error"})
SUPPORTED_IMAGE_TRANSFER_MODES = frozenset({"copy"})


@dataclass(frozen=True, slots=True)
class SourceSettings:
    """BDD100K source dataset locations and format."""

    dataset: str
    task: str
    source_format: str
    train_images_directory: Path
    validation_images_directory: Path
    train_annotations_file: Path
    validation_annotations_file: Path


@dataclass(frozen=True, slots=True)
class SelectionSettings:
    """Deterministic pilot selection settings."""

    mode: str
    strategy: str
    random_seed: int
    train_image_limit: int
    validation_image_limit: int
    preserve_source_splits: bool
    require_all_classes: bool
    minimum_annotations_per_class: int | None
    require_minimum_annotations: bool


@dataclass(frozen=True, slots=True)
class SchemaSettings:
    """Canonical class-schema settings."""

    path: Path
    class_count: int
    unknown_category: str


@dataclass(frozen=True, slots=True)
class OutputSettings:
    """Ingestion output locations."""

    images_root: Path
    labels_root: Path
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class PolicySettings:
    """File transfer and execution policies."""

    image_transfer_mode: str
    overwrite_existing: bool
    verify_source_files: bool
    deterministic_selection: bool


@dataclass(frozen=True, slots=True)
class DatasetIngestionConfig:
    """Complete dataset ingestion configuration."""

    version: int
    source: SourceSettings
    selection: SelectionSettings
    schema: SchemaSettings
    output: OutputSettings
    policy: PolicySettings


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"'{name}' must be a YAML mapping.")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")
    return value.strip()


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"'{name}' must be a boolean.")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{name}' must be a non-negative integer.")
    return value


def _selection_balance_settings(
    selection: dict[str, Any],
    strategy: str,
) -> tuple[int | None, bool]:
    target_name = "selection.minimum_annotations_per_class"
    require_name = "selection.require_minimum_annotations"

    if strategy == "annotation_balanced_then_seeded_random":
        return (
            _positive_int(
                selection.get("minimum_annotations_per_class"),
                target_name,
            ),
            _boolean(
                selection.get("require_minimum_annotations"),
                require_name,
            ),
        )

    if "minimum_annotations_per_class" in selection:
        raise ValueError(
            f'{target_name} is only supported by the '
            'annotation-balanced selection strategy.'
        )

    if "require_minimum_annotations" in selection:
        require_minimum = _boolean(
            selection.get("require_minimum_annotations"),
            require_name,
        )

        if require_minimum:
            raise ValueError(
                f'{require_name} can only be enabled for the '
                'annotation-balanced selection strategy.'
            )

    return None, False


def _project_path(value: Any, name: str) -> Path:
    path = Path(_text(value, name))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _choice(
    value: Any,
    name: str,
    supported: frozenset[str],
) -> str:
    normalized = _text(value, name).lower()

    if normalized not in supported:
        allowed = ", ".join(sorted(supported))
        raise ValueError(f"'{name}' must be one of: {allowed}.")

    return normalized


def load_config(config_path: str | Path) -> DatasetIngestionConfig:
    """Load and validate a dataset ingestion YAML file."""
    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset ingestion configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        root = _mapping(yaml.safe_load(file), "root")

    source = _mapping(root.get("source"), "source")
    selection = _mapping(root.get("selection"), "selection")
    schema = _mapping(root.get("schema"), "schema")
    output = _mapping(root.get("output"), "output")
    policy = _mapping(root.get("policy"), "policy")

    version = _positive_int(root.get("version"), "version")

    if version != 1:
        raise ValueError(
            f"Unsupported dataset ingestion configuration version: {version}"
        )

    train_images_directory = _project_path(
        source.get("train_images_directory"),
        "source.train_images_directory",
    )
    validation_images_directory = _project_path(
        source.get("validation_images_directory"),
        "source.validation_images_directory",
    )
    train_annotations_file = _project_path(
        source.get("train_annotations_file"),
        "source.train_annotations_file",
    )
    validation_annotations_file = _project_path(
        source.get("validation_annotations_file"),
        "source.validation_annotations_file",
    )
    schema_path = _project_path(
        schema.get("path"),
        "schema.path",
    )
    images_root = _project_path(
        output.get("images_root"),
        "output.images_root",
    )
    labels_root = _project_path(
        output.get("labels_root"),
        "output.labels_root",
    )
    manifest_path = _project_path(
        output.get("manifest_path"),
        "output.manifest_path",
    )

    if train_images_directory == validation_images_directory:
        raise ValueError(
            "Training and validation image directories must be different."
        )

    if train_annotations_file == validation_annotations_file:
        raise ValueError(
            "Training and validation annotation files must be different."
        )

    if train_annotations_file.suffix.lower() != ".json":
        raise ValueError(
            "'source.train_annotations_file' must use the .json suffix."
        )

    if validation_annotations_file.suffix.lower() != ".json":
        raise ValueError(
            "'source.validation_annotations_file' must use the .json suffix."
        )

    if schema_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(
            "'schema.path' must use the .yaml or .yml suffix."
        )

    if images_root == labels_root:
        raise ValueError(
            "Image and label output roots must be different."
        )

    if manifest_path.suffix.lower() != ".csv":
        raise ValueError(
            "'output.manifest_path' must use the .csv suffix."
        )

    selection_strategy = _choice(
        selection.get("strategy"),
        "selection.strategy",
        SUPPORTED_SELECTION_STRATEGIES,
    )
    (
        minimum_annotations_per_class,
        require_minimum_annotations,
    ) = _selection_balance_settings(
        selection,
        selection_strategy,
    )

    return DatasetIngestionConfig(
        version=version,
        source=SourceSettings(
            dataset=_choice(
                source.get("dataset"),
                "source.dataset",
                SUPPORTED_DATASETS,
            ),
            task=_choice(
                source.get("task"),
                "source.task",
                SUPPORTED_TASKS,
            ),
            source_format=_choice(
                source.get("format"),
                "source.format",
                SUPPORTED_SOURCE_FORMATS,
            ),
            train_images_directory=train_images_directory,
            validation_images_directory=validation_images_directory,
            train_annotations_file=train_annotations_file,
            validation_annotations_file=validation_annotations_file,
        ),
        selection=SelectionSettings(
            mode=_choice(
                selection.get("mode"),
                "selection.mode",
                SUPPORTED_SELECTION_MODES,
            ),
            strategy=selection_strategy,
            random_seed=_non_negative_int(
                selection.get("random_seed"),
                "selection.random_seed",
            ),
            train_image_limit=_positive_int(
                selection.get("train_image_limit"),
                "selection.train_image_limit",
            ),
            validation_image_limit=_positive_int(
                selection.get("validation_image_limit"),
                "selection.validation_image_limit",
            ),
            preserve_source_splits=_boolean(
                selection.get("preserve_source_splits"),
                "selection.preserve_source_splits",
            ),
            require_all_classes=_boolean(
                selection.get("require_all_classes"),
                "selection.require_all_classes",
            ),
            minimum_annotations_per_class=(
                minimum_annotations_per_class
            ),
            require_minimum_annotations=require_minimum_annotations,
        ),
        schema=SchemaSettings(
            path=schema_path,
            class_count=_positive_int(
                schema.get("class_count"),
                "schema.class_count",
            ),
            unknown_category=_choice(
                schema.get("unknown_category"),
                "schema.unknown_category",
                SUPPORTED_UNKNOWN_CATEGORY_POLICIES,
            ),
        ),
        output=OutputSettings(
            images_root=images_root,
            labels_root=labels_root,
            manifest_path=manifest_path,
        ),
        policy=PolicySettings(
            image_transfer_mode=_choice(
                policy.get("image_transfer_mode"),
                "policy.image_transfer_mode",
                SUPPORTED_IMAGE_TRANSFER_MODES,
            ),
            overwrite_existing=_boolean(
                policy.get("overwrite_existing"),
                "policy.overwrite_existing",
            ),
            verify_source_files=_boolean(
                policy.get("verify_source_files"),
                "policy.verify_source_files",
            ),
            deterministic_selection=_boolean(
                policy.get("deterministic_selection"),
                "policy.deterministic_selection",
            ),
        ),
    )
