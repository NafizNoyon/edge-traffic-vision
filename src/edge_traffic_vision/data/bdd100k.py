from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Bdd100kBoundingBox:
    """One validated BDD100K axis-aligned bounding box."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        """Return bounding-box width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Return bounding-box height in pixels."""
        return self.y2 - self.y1


@dataclass(frozen=True, slots=True)
class Bdd100kDetectionLabel:
    """One BDD100K object-detection label."""

    label_id: str | None
    category: str
    box: Bdd100kBoundingBox
    attributes: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Bdd100kDetectionFrame:
    """One annotated BDD100K image frame."""

    name: str
    attributes: dict[str, Any]
    labels: tuple[Bdd100kDetectionLabel, ...]


@dataclass(frozen=True, slots=True)
class Bdd100kDetectionDataset:
    """Parsed BDD100K detection annotation dataset."""

    source_path: Path
    frames: tuple[Bdd100kDetectionFrame, ...]

    @property
    def frame_count(self) -> int:
        """Return the number of parsed frames."""
        return len(self.frames)

    @property
    def annotation_count(self) -> int:
        """Return the total number of parsed detection labels."""
        return sum(len(frame.labels) for frame in self.frames)


def _mapping(value: Any, name: str) -> dict[Any, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"'{name}' must be a JSON object.")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")
    return value.strip()


def _optional_identifier(value: Any, name: str) -> str | None:
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"'{name}' must be a string, integer, or null.")

    normalized = str(value).strip()

    if not normalized:
        raise ValueError(f"'{name}' must not be empty.")

    return normalized


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{name}' must be a finite number.")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise ValueError(f"'{name}' must be a finite number.")

    return normalized


def _attributes(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}

    raw_attributes = _mapping(value, name)
    attributes: dict[str, Any] = {}

    for raw_key, raw_value in raw_attributes.items():
        key = _text(raw_key, f"{name}.key")
        attributes[key] = raw_value

    return attributes


def _parse_box(
    value: Any,
    context: str,
) -> Bdd100kBoundingBox:
    raw_box = _mapping(value, f"{context}.box2d")

    x1 = _number(raw_box.get("x1"), f"{context}.box2d.x1")
    y1 = _number(raw_box.get("y1"), f"{context}.box2d.y1")
    x2 = _number(raw_box.get("x2"), f"{context}.box2d.x2")
    y2 = _number(raw_box.get("y2"), f"{context}.box2d.y2")

    if x2 <= x1:
        raise ValueError(
            f"'{context}.box2d' must have x2 greater than x1."
        )

    if y2 <= y1:
        raise ValueError(
            f"'{context}.box2d' must have y2 greater than y1."
        )

    return Bdd100kBoundingBox(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _parse_label(
    value: Any,
    frame_index: int,
    label_index: int,
) -> Bdd100kDetectionLabel:
    context = f"frames[{frame_index}].labels[{label_index}]"
    raw_label = _mapping(value, context)

    return Bdd100kDetectionLabel(
        label_id=_optional_identifier(
            raw_label.get("id"),
            f"{context}.id",
        ),
        category=_text(
            raw_label.get("category"),
            f"{context}.category",
        ),
        box=_parse_box(
            raw_label.get("box2d"),
            context,
        ),
        attributes=_attributes(
            raw_label.get("attributes"),
            f"{context}.attributes",
        ),
    )


def _parse_labels(
    value: Any,
    frame_index: int,
) -> tuple[Bdd100kDetectionLabel, ...]:
    if value is None:
        return ()

    if not isinstance(value, list):
        raise TypeError(
            f"'frames[{frame_index}].labels' must be a JSON array."
        )

    return tuple(
        _parse_label(
            raw_label,
            frame_index,
            label_index,
        )
        for label_index, raw_label in enumerate(value)
    )


def _parse_frame(
    value: Any,
    frame_index: int,
) -> Bdd100kDetectionFrame:
    context = f"frames[{frame_index}]"
    raw_frame = _mapping(value, context)
    name = _text(raw_frame.get("name"), f"{context}.name")

    if name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(
            f"'{context}.name' must contain only an image filename."
        )

    return Bdd100kDetectionFrame(
        name=name,
        attributes=_attributes(
            raw_frame.get("attributes"),
            f"{context}.attributes",
        ),
        labels=_parse_labels(
            raw_frame.get("labels"),
            frame_index,
        ),
    )


def load_detection_annotations(
    annotation_path: str | Path,
) -> Bdd100kDetectionDataset:
    """Load and validate a BDD100K detection annotation JSON file."""
    path = Path(annotation_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"BDD100K detection annotation file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        raw_dataset = json.load(file)

    if not isinstance(raw_dataset, list):
        raise TypeError(
            "BDD100K detection annotation root must be a JSON array."
        )

    if not raw_dataset:
        raise ValueError(
            "BDD100K detection annotation file must contain frames."
        )

    frames: list[Bdd100kDetectionFrame] = []
    observed_names: set[str] = set()

    for frame_index, raw_frame in enumerate(raw_dataset):
        frame = _parse_frame(raw_frame, frame_index)
        normalized_name = frame.name.casefold()

        if normalized_name in observed_names:
            raise ValueError(
                f"Duplicate BDD100K frame name: {frame.name}"
            )

        observed_names.add(normalized_name)
        frames.append(frame)

    return Bdd100kDetectionDataset(
        source_path=path,
        frames=tuple(frames),
    )
