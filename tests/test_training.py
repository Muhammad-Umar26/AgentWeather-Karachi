"""Checks that need no model training (safe on a low-power PC)."""
import numpy as np
import pandas as pd
from agentweather.pipeline import process
from agentweather.training import data, evaluate, models
from tests.test_features import make_raw


def test_split_has_no_target_overlap():
    train, val = data.time_split(process(make_raw(24 * 30)))
    assert train.index.max() + pd.Timedelta(hours=24) < val.index.min()
    assert val["target_aqi"].notna().all()


def test_naive_baseline_is_value_at_origin():
    feats = process(make_raw())
    pred = models.Naive("aqi").predict(feats)
    assert np.array_equal(pred, feats["aqi"].to_numpy())
    assert set(models.Naive("rain_prob").predict(feats)) <= {0.0, 1.0}


def test_model_inputs_exclude_targets():
    cols = data.model_columns(process(make_raw()))
    assert cols and not any(c.startswith(("target_", "source_")) for c in cols)


def test_scores_and_promotion_rule():
    s = evaluate.scores([1, 2, 3, np.nan], [1, 2, 5, 4])
    assert s["n"] == 3 and np.isclose(s["mae"], 2 / 3)
    assert evaluate.should_promote(1.0, None)
    assert evaluate.should_promote(1.0, 1.1)
    assert not evaluate.should_promote(1.1, 1.1)


def test_direction_error_wraps_around_north():
    deg = np.deg2rad([359.0])
    other = np.deg2rad([1.0])
    err = evaluate.direction_error_deg(-5 * np.sin(deg), -5 * np.cos(deg), -5 * np.sin(other), -5 * np.cos(other))
    assert np.isclose(err, 2.0, atol=1e-6)


def test_delta_model_adds_predicted_change_to_current_value():
    feats = process(make_raw())
    model = models.SklearnModel("aqi", "ridge", delta=True)
    model.columns = data.model_columns(feats)
    model.est = type("Stub", (), {"predict": lambda self, X: np.full(len(X), 2.0)})()
    assert model.name == "ridge_delta"
    assert np.allclose(model.predict(feats), np.clip(feats["aqi"].to_numpy() + 2.0, 0, 500))
