from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from metr_model_comparison import (
    HORIZON,
    INPUT_STEPS,
    _window_arrays,
    build_panel,
    calendar_features,
    load_timesfm_origin_metrics,
    merge_origin_metrics,
    prepare_supervised_data,
)


def test_calendar_features_have_expected_ranges() -> None:
    index = pd.date_range("2026-01-04", periods=4, freq="5min")
    tod, dow = calendar_features(index, num_nodes=3)
    assert tod.shape == (4, 3)
    assert dow.shape == (4, 3)
    assert np.all((tod >= 0) & (tod < 1))
    assert np.all(dow == 6)


def test_window_arrays_preserve_shapes_and_raw_targets() -> None:
    values = np.arange(2 * 50, dtype=np.float32).reshape(2, 50) + 1
    timestamps = pd.date_range("2026-01-01", periods=50, freq="5min")
    origins = np.asarray([INPUT_STEPS, INPUT_STEPS + 1])
    dcrnn, staeformer, targets = _window_arrays(
        values, timestamps, origins, mean=10.0, std=2.0
    )
    assert dcrnn.shape == (2, INPUT_STEPS, 2, 2)
    assert staeformer.shape == (2, INPUT_STEPS, 2, 3)
    assert targets.shape == (2, HORIZON, 2, 1)
    np.testing.assert_array_equal(
        targets[0, :, :, 0], values[:, INPUT_STEPS : INPUT_STEPS + HORIZON].T
    )


def test_supervised_missing_inputs_do_not_use_validation_targets() -> None:
    values = np.arange(1, 121, dtype=np.float32)[None, :]
    values[0, 79] = 0
    values[0, 92] = 0
    timestamps = pd.date_range("2026-01-01", periods=120, freq="5min")
    panel = SimpleNamespace(target_values=values, target_names=["a"], origins=[108])
    before = prepare_supervised_data(panel, timestamps, selection_end=100)
    values[0, 80] += 40
    after = prepare_supervised_data(panel, timestamps, selection_end=100)

    assert before.mean == after.mean
    assert before.std == after.std
    # Only origin 80 has a complete validation horizon, ending before marker 92.
    assert len(before.validation) == 1
    assert len(before.train) == 56
    for feature in (0, 1):
        np.testing.assert_array_equal(
            before.validation[0][feature], after.validation[0][feature]
        )
    assert before.validation[0][2][0, 0, 0] == 81
    assert after.validation[0][2][0, 0, 0] == 121


def test_merge_origin_metrics_requires_identical_origins() -> None:
    base = [{"origin": 10, "timestamp": "x", "metrics": {"a": {"mae": 1.0}}}]
    addition = [
        {"origin": 10, "timestamp": "x", "metrics": {"b": {"mae": 2.0}}}
    ]
    merged = merge_origin_metrics(base, [addition])
    assert set(merged[0]["metrics"]) == {"a", "b"}


def test_existing_timesfm_artifact_uses_panel_timestamp_schema() -> None:
    panel, _, _ = build_panel()
    rows = load_timesfm_origin_metrics(panel)
    assert rows[0]["timestamp"] == panel.timestamps[rows[0]["origin"]]
