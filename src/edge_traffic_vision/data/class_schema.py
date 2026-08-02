from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SUPPORTED_DATASETS = frozenset({"bdd100k"})
SUPPORTED_UNKNOWN_CATEGORY_POLICIES = frozenset({"error"})
CANONICAL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class ClassSchemaPolicy:
    """Canonical class-schema behavior policy."""

    preserve_native_categories: bool
    unknown_category: str
    ignored_source_categories: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClassSchema:
    """Validated canonical object-detection class schema."""

    version: int
    dataset: str
    class_count: int
    classes: dict[int, str]
    source_mapping: dict[str, int]
    policy: ClassSchemaPolicy

    @property
    def class_names(self) -> tuple[str, ...]:
        """Return canonical class names ordered by class identifier."""
        return tuple(
            self.classes[class_id]
            for class_id in range(self.class_count)
        )


def _mapping(value: Any, name: str) -> dict[Any, Any]:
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


def _lowercase_text_sequence(
    value: Any,
    name: str,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"'{name}' must be a YAML list.")

    items: list[str] = []
    observed: set[str] = set()

    for index, raw_item in enumerate(value):
        item = _text(raw_item, f"{name}[{index}]")

        if item != item.lower():
            raise ValueError(
                "Ignored source category names must use "
                "lowercase text."
            )

        if item in observed:
            raise ValueError(
                f"'{name}' must not contain duplicate entries."
            )

        observed.add(item)
        items.append(item)

    return tuple(items)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _class_id(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{name}' must be a non-negative integer.")
    return value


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


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_class_schema(schema_path: str | Path) -> ClassSchema:
    """Load and strictly validate a canonical class-schema YAML file."""
    path = _project_path(schema_path)

    if not path.is_file():
        raise FileNotFoundError(f"Class schema not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        root = _mapping(yaml.safe_load(file), "root")

    version = _positive_int(root.get("version"), "version")

    if version != 1:
        raise ValueError(
            f"Unsupported class schema version: {version}"
        )

    dataset = _choice(
        root.get("dataset"),
        "dataset",
        SUPPORTED_DATASETS,
    )
    class_count = _positive_int(
        root.get("class_count"),
        "class_count",
    )

    raw_classes = _mapping(root.get("classes"), "classes")
    classes: dict[int, str] = {}

    for raw_class_id, raw_class_name in raw_classes.items():
        class_id = _class_id(
            raw_class_id,
            "classes.class_id",
        )
        class_name = _text(
            raw_class_name,
            f"classes.{class_id}",
        )

        if not CANONICAL_NAME_PATTERN.fullmatch(class_name):
            raise ValueError(
                f"Canonical class name '{class_name}' must use "
                "lowercase snake_case."
            )

        classes[class_id] = class_name

    expected_class_ids = set(range(class_count))
    actual_class_ids = set(classes)

    if actual_class_ids != expected_class_ids:
        raise ValueError(
            "Class identifiers must be contiguous from 0 to "
            f"{class_count - 1}."
        )

    if len(set(classes.values())) != class_count:
        raise ValueError("Canonical class names must be unique.")

    raw_source_mapping = _mapping(
        root.get("source_mapping"),
        "source_mapping",
    )
    source_mapping: dict[str, int] = {}

    for raw_source_name, raw_class_id in raw_source_mapping.items():
        source_name = _text(
            raw_source_name,
            "source_mapping.source_name",
        )

        if source_name != source_name.lower():
            raise ValueError(
                "Source category names must use lowercase text."
            )

        class_id = _class_id(
            raw_class_id,
            f"source_mapping.{source_name}",
        )

        if class_id not in expected_class_ids:
            raise ValueError(
                f"Source category '{source_name}' maps to invalid "
                f"class identifier {class_id}."
            )

        source_mapping[source_name] = class_id

    if set(source_mapping.values()) != expected_class_ids:
        raise ValueError(
            "Source mapping must cover every canonical class identifier."
        )

    policy = _mapping(root.get("policy"), "policy")
    ignored_source_categories = _lowercase_text_sequence(
        policy.get("ignored_source_categories", []),
        "policy.ignored_source_categories",
    )
    overlapping_categories = set(source_mapping).intersection(
        ignored_source_categories
    )

    if overlapping_categories:
        categories = ", ".join(sorted(overlapping_categories))
        raise ValueError(
            "Ignored source categories must not also appear in "
            f"source_mapping: {categories}."
        )

    return ClassSchema(
        version=version,
        dataset=dataset,
        class_count=class_count,
        classes=classes,
        source_mapping=source_mapping,
        policy=ClassSchemaPolicy(
            preserve_native_categories=_boolean(
                policy.get("preserve_native_categories"),
                "policy.preserve_native_categories",
            ),
            unknown_category=_choice(
                policy.get("unknown_category"),
                "policy.unknown_category",
                SUPPORTED_UNKNOWN_CATEGORY_POLICIES,
            ),
            ignored_source_categories=ignored_source_categories,
        ),
    )
