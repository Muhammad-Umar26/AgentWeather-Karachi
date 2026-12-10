"""Metrics and the model-promotion rule."""
import numpy as np


def scores(y_true, y_pred):
    """RMSE, MAE and R2 over rows where both values exist."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) == 0:
        raise ValueError("nothing to score")
    err = p - y
    total = float(((y - y.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / total) if total > 0 else float("nan"), "n": int(len(y))}


def should_promote(candidate_rmse, champion_rmse, min_gain=1e-9):
    """Replace the champion only if the candidate is strictly better on the SAME validation window."""
    return champion_rmse is None or candidate_rmse < champion_rmse - min_gain


def direction_error_deg(true_u, true_v, pred_u, pred_v, min_speed=2.0):
    """Mean absolute circular error of wind direction, ignoring near-calm hours."""
    tu, tv, pu, pv = (np.asarray(a, dtype=float) for a in (true_u, true_v, pred_u, pred_v))
    ok = (np.hypot(tu, tv) >= min_speed) & ~np.isnan(pu + pv)
    diff = np.degrees(np.arctan2(tu[ok], tv[ok]) - np.arctan2(pu[ok], pv[ok]))
    return float(np.abs((diff + 180) % 360 - 180).mean())
