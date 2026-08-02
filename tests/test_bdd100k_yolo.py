from __future__ import annotations

import math

import pytest

from edge_traffic_vision.data.bdd100k import (
    Bdd100kBoundingBox,
    Bdd100kDetectionFrame,
    Bdd100kDetectionLabel,
)
from edge_traffic_vision.data.bdd100k_yolo import (
    convert_bdd100k_frame,
    convert_bdd100k_label,
    serialize_yolo_annotations,
)
from edge_traffic_vision.data.class_schema import (
    ClassSchema,
    ClassSchemaPolicy,
)
from edge_traffic_vision.data.yolo import YoloAnnotation


def _schema() -> ClassSchema:
    """Create a canonical BDD100K class schema for testing."""
    return ClassSchema(
        version=1,
        dataset="bdd100k",
        class_count=10,
        classes={
            0: "person",
            1: "rider",
            2: "car",
            3: "truck",
            4: "bus",
            5: "train",
            6: "motorcycle",
            7: "bicycle",
            8: "traffic_light",
            9: "traffic_sign",
        },
        source_mapping={
            "pedestrian": 0,
            "rider": 1,
            "car": 2,
            "truck": 3,
            "bus": 4,
            "train": 5,
            "motorcycle": 6,
            "bicycle": 7,
            "traffic light": 8,
            "traffic sign": 9,
        },
        policy=ClassSchemaPolicy(
            preserve_native_categories=True,
            unknown_category="error",
            ignored_source_categories=(
                "other person",
                "other vehicle",
                "trailer",
            ),
        ),
    )


def _label(
    *,
    category: str = "car",
    box: Bdd100kBoundingBox | None = None,
    label_id: str | None = "label-1",
) -> Bdd100kDetectionLabel:
    """Create one BDD100K detection label for testing."""
    return Bdd100kDetectionLabel(
        label_id=label_id,
        category=category,
        box=box
        or Bdd100kBoundingBox(
            x1=100.0,
            y1=50.0,
            x2=300.0,
            y2=200.0,
        ),
        attributes={},
    )


def _annotation(
    *,
    class_id: int = 2,
    x_center: float = 0.5,
    y_center: float = 0.5,
    width: float = 0.25,
    height: float = 0.25,
) -> YoloAnnotation:
    """Create one normalized YOLO annotation for testing."""
    return YoloAnnotation(
        class_id=class_id,
        x_center=x_center,
        y_center=y_center,
        width=width,
        height=height,
    )


def test_convert_label_returns_expected_annotation() -> None:
    converted = convert_bdd100k_label(
        _label(),
        _schema(),
        image_width=400,
        image_height=300,
    )

    assert converted.source_label_id == "label-1"
    assert converted.source_category == "car"
    assert converted.annotation.class_id == 2
    assert converted.annotation.x_center == pytest.approx(0.5)
    assert converted.annotation.y_center == pytest.approx(
        0.4166666667
    )
    assert converted.annotation.width == pytest.approx(0.5)
    assert converted.annotation.height == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("source_category", "expected_class_id"),
    [
        ("pedestrian", 0),
        ("motorcycle", 6),
        ("bicycle", 7),
        ("traffic sign", 9),
    ],
)
def test_source_categories_map_to_canonical_class_ids(
    source_category: str,
    expected_class_id: int,
) -> None:
    converted = convert_bdd100k_label(
        _label(category=source_category),
        _schema(),
        image_width=400,
        image_height=300,
    )

    assert converted.annotation.class_id == expected_class_id


def test_convert_frame_preserves_annotation_order() -> None:
    frame = Bdd100kDetectionFrame(
        name="sample.jpg",
        attributes={},
        labels=(
            _label(category="car", label_id="car-1"),
            _label(category="pedestrian", label_id="person-1"),
        ),
    )

    converted = convert_bdd100k_frame(
        frame,
        _schema(),
        image_width=400,
        image_height=300,
    )

    assert tuple(
        item.source_label_id
        for item in converted
    ) == (
        "car-1",
        "person-1",
    )
    assert tuple(
        item.annotation.class_id
        for item in converted
    ) == (
        2,
        0,
    )


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Unknown BDD100K category",
    ):
        convert_bdd100k_label(
            _label(category="unknown"),
            _schema(),
            image_width=400,
            image_height=300,
        )


def test_uppercase_category_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must use lowercase text",
    ):
        convert_bdd100k_label(
            _label(category="Car"),
            _schema(),
            image_width=400,
            image_height=300,
        )


@pytest.mark.parametrize(
    ("dimension_name", "invalid_value"),
    [
        ("image_width", 0),
        ("image_height", 0),
        ("image_width", True),
    ],
)
def test_invalid_image_dimensions_are_rejected(
    dimension_name: str,
    invalid_value: int | bool,
) -> None:
    dimensions = {
        "image_width": 400,
        "image_height": 300,
    }
    dimensions[dimension_name] = invalid_value

    with pytest.raises(
        ValueError,
        match="must be a positive integer",
    ):
        convert_bdd100k_label(
            _label(),
            _schema(),
            image_width=dimensions["image_width"],
            image_height=dimensions["image_height"],
        )


@pytest.mark.parametrize(
    "box",
    [
        Bdd100kBoundingBox(
            x1=-1.0,
            y1=0.0,
            x2=10.0,
            y2=10.0,
        ),
        Bdd100kBoundingBox(
            x1=0.0,
            y1=-1.0,
            x2=10.0,
            y2=10.0,
        ),
        Bdd100kBoundingBox(
            x1=0.0,
            y1=0.0,
            x2=401.0,
            y2=10.0,
        ),
        Bdd100kBoundingBox(
            x1=0.0,
            y1=0.0,
            x2=10.0,
            y2=301.0,
        ),
    ],
)
def test_out_of_bounds_boxes_are_rejected(
    box: Bdd100kBoundingBox,
) -> None:
    with pytest.raises(
        ValueError,
        match="outside the image",
    ):
        convert_bdd100k_label(
            _label(box=box),
            _schema(),
            image_width=400,
            image_height=300,
        )


def test_empty_annotation_collection_serializes_to_empty_text() -> None:
    assert serialize_yolo_annotations([]) == ""


def test_serializer_uses_requested_precision() -> None:
    serialized = serialize_yolo_annotations(
        [
            _annotation(
                x_center=0.1234567,
                y_center=0.7654321,
                width=0.25,
                height=0.5,
            )
        ],
        precision=3,
    )

    assert serialized == (
        "2 0.123 0.765 0.250 0.500\n"
    )


@pytest.mark.parametrize(
    "invalid_precision",
    [
        0,
        13,
        True,
        1.5,
    ],
)
def test_invalid_precision_is_rejected(
    invalid_precision: object,
) -> None:
    with pytest.raises(
        ValueError,
        match="precision",
    ):
        serialize_yolo_annotations(
            [_annotation()],
            precision=invalid_precision,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_class_id",
    [
        -1,
        True,
    ],
)
def test_invalid_class_identifier_is_rejected(
    invalid_class_id: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="class identifier",
    ):
        serialize_yolo_annotations(
            [
                _annotation(
                    class_id=invalid_class_id,
                )
            ]
        )


@pytest.mark.parametrize(
    ("coordinate_name", "invalid_value"),
    [
        ("x_center", math.nan),
        ("width", math.inf),
    ],
)
def test_non_finite_yolo_coordinates_are_rejected(
    coordinate_name: str,
    invalid_value: float,
) -> None:
    values = {
        "x_center": 0.5,
        "y_center": 0.5,
        "width": 0.25,
        "height": 0.25,
    }
    values[coordinate_name] = invalid_value

    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        serialize_yolo_annotations(
            [
                _annotation(
                    x_center=values["x_center"],
                    y_center=values["y_center"],
                    width=values["width"],
                    height=values["height"],
                )
            ]
        )


@pytest.mark.parametrize(
    ("coordinate_name", "invalid_value"),
    [
        ("x_center", -0.1),
        ("y_center", 1.1),
        ("width", 0.0),
        ("height", 1.1),
    ],
)
def test_non_normalized_yolo_coordinates_are_rejected(
    coordinate_name: str,
    invalid_value: float,
) -> None:
    values = {
        "x_center": 0.5,
        "y_center": 0.5,
        "width": 0.25,
        "height": 0.25,
    }
    values[coordinate_name] = invalid_value

    with pytest.raises(
        ValueError,
        match="must be normalized",
    ):
        serialize_yolo_annotations(
            [
                _annotation(
                    x_center=values["x_center"],
                    y_center=values["y_center"],
                    width=values["width"],
                    height=values["height"],
                )
            ]
        )

def test_convert_frame_skips_explicitly_ignored_categories() -> None:
    frame = Bdd100kDetectionFrame(
        name="sample.jpg",
        attributes={},
        labels=(
            _label(category="car", label_id="car-1"),
            _label(category="trailer", label_id="ignored-1"),
            _label(category="pedestrian", label_id="person-1"),
        ),
    )

    converted = convert_bdd100k_frame(
        frame,
        _schema(),
        image_width=400,
        image_height=300,
    )

    assert tuple(
        item.source_label_id for item in converted
    ) == ("car-1", "person-1")
    assert tuple(
        item.annotation.class_id for item in converted
    ) == (2, 0)


def test_direct_conversion_rejects_ignored_category() -> None:
    with pytest.raises(
        ValueError,
        match="configured to be ignored",
    ):
        convert_bdd100k_label(
            _label(category="trailer"),
            _schema(),
            image_width=400,
            image_height=300,
        )
