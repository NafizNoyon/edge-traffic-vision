from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edge_traffic_vision.evaluation import backend_benchmark


def test_parse_arguments_uses_default_config() -> None:
    args = backend_benchmark.parse_arguments([])
    assert args.config == backend_benchmark.DEFAULT_CONFIG_PATH


def test_load_config_requires_mapping(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("- item\n", encoding="utf-8")

    with pytest.raises(TypeError, match="must be a mapping"):
        backend_benchmark.load_config(config)


def test_positive_integer_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="must be an integer"):
        backend_benchmark.positive_integer({"value": True}, "value")


def test_non_negative_integer_accepts_zero() -> None:
    assert (
        backend_benchmark.non_negative_integer(
            {"value": 0},
            "value",
        )
        == 0
    )


def test_positive_float_rejects_zero() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        backend_benchmark.positive_float({"value": 0}, "value")


def test_channel_first_output_preserves_expected_shape() -> None:
    value = np.zeros((1, 14, 2100), dtype=np.float32)
    result = backend_benchmark.channel_first_output(value, 10)
    assert result.shape == (1, 14, 2100)


def test_channel_first_output_transposes_anchor_first_shape() -> None:
    value = np.zeros((1, 2100, 14), dtype=np.float32)
    result = backend_benchmark.channel_first_output(value, 10)
    assert result.shape == (1, 14, 2100)


def test_channel_first_output_rejects_unknown_shape() -> None:
    value = np.zeros((1, 15, 2100), dtype=np.float32)

    with pytest.raises(ValueError, match="detector channels"):
        backend_benchmark.channel_first_output(value, 10)


def test_compare_raw_outputs_passes_close_arrays() -> None:
    pytorch = np.ones((1, 14, 4), dtype=np.float32)
    onnx = pytorch.copy()
    onnx[:, :4, :] += 0.001
    onnx[:, 4:, :] += 0.000001

    result = backend_benchmark.compare_raw_outputs(
        pytorch,
        onnx,
        class_count=10,
        maximum_box_delta=0.1,
        maximum_score_delta=0.001,
        maximum_mean_delta=0.01,
    )

    assert result["passed"] is True
    assert result["shape_match"] is True


def test_compare_raw_outputs_fails_large_score_delta() -> None:
    pytorch = np.zeros((1, 14, 4), dtype=np.float32)
    onnx = pytorch.copy()
    onnx[:, 4:, :] = 0.1

    result = backend_benchmark.compare_raw_outputs(
        pytorch,
        onnx,
        class_count=10,
        maximum_box_delta=0.1,
        maximum_score_delta=0.001,
        maximum_mean_delta=0.1,
    )

    assert result["passed"] is False


def test_calculate_latency_statistics() -> None:
    result = backend_benchmark.calculate_latency_statistics(
        [10.0, 20.0, 30.0]
    )

    assert result["mean_ms"] == 20.0
    assert result["throughput_fps"] == 50.0


def test_calculate_latency_statistics_requires_two_values() -> None:
    with pytest.raises(ValueError, match="At least two"):
        backend_benchmark.calculate_latency_statistics([10.0])


def test_write_csv_records(tmp_path: Path) -> None:
    output = tmp_path / "runs.csv"

    backend_benchmark.write_csv_records(
        output,
        [{"run": 1, "latency_ms": 10.0}],
        [{"run": 1, "latency_ms": 5.0}],
    )

    content = output.read_text(encoding="utf-8")
    assert "pytorch" in content
    assert "onnx_runtime" in content


def test_main_returns_two_for_benchmark_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        backend_benchmark,
        "run_benchmark_command",
        lambda path: (_ for _ in ()).throw(ValueError("invalid")),
    )

    assert (
        backend_benchmark.main(
            ["--config", "invalid.yaml"]
        )
        == 2
    )
    assert (
        "Backend benchmark error: invalid"
        in capsys.readouterr().err
    )


def test_main_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        backend_benchmark,
        "run_benchmark_command",
        lambda path: 0,
    )

    assert (
        backend_benchmark.main(
            ["--config", "config.yaml"]
        )
        == 0
    )
