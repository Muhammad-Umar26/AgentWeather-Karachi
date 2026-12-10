"""Model families. Every model has fit(train_df) and predict(df) -> one 24h-ahead value per row,
where row t is the forecast ORIGIN. Sequence models need a contiguous hourly df (history included).
torch and statsmodels are imported lazily so light jobs don't need them.
"""
import numpy as np
import pandas as pd
from agentweather.config import HORIZON_H
from agentweather.training.data import TARGETS, clip, model_columns

SEED = 42


class Model:
    family = "base"

    def __init__(self, target):
        self.target = target
        self.y_col, self.now_col, self.kind = TARGETS[target]


class Naive(Model):
    """Baseline: the value 24 hours before the predicted time, i.e. the value at the origin."""
    family = "baseline"
    name = "naive"

    def fit(self, train):
        return self

    def predict(self, df):
        values = df[self.now_col].to_numpy(dtype=float)
        if self.kind == "classification":
            values = (values >= 0.1).astype(float)
        return values


class SklearnModel(Model):
    """Ridge / logistic regression and Random Forest on the engineered features.
    With delta=True the model learns the 24h CHANGE and adds it back to the value at the origin."""
    family = "classical_ml"

    def __init__(self, target, name, fast=False, delta=False):
        super().__init__(target)
        self.algorithm, self.fast, self.delta = name, fast, delta
        self.name = f"{name}_delta" if delta else name

    def _build(self):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        classify = self.kind == "classification"
        if self.algorithm == "random_forest":
            cls = RandomForestClassifier if classify else RandomForestRegressor
            forest = cls(n_estimators=80 if self.fast else 150, max_depth=12, min_samples_leaf=10,
                         max_features=0.3, n_jobs=-1, random_state=SEED)
            return make_pipeline(SimpleImputer(strategy="median"), forest)
        if classify:
            est, grid = LogisticRegression(max_iter=2000), {"C": [0.01, 0.1, 1.0]}
            scoring = "neg_brier_score"
        else:
            est, grid = Ridge(), {"alpha": [1.0, 10.0, 100.0, 1000.0]}
            scoring = "neg_root_mean_squared_error"
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        step = pipe.steps[-1][0]
        return GridSearchCV(pipe, {f"{step}__{k}": v for k, v in grid.items()},
                            cv=TimeSeriesSplit(n_splits=3, gap=HORIZON_H), scoring=scoring)

    def fit(self, train):
        self.columns = model_columns(train)
        y = train[self.y_col]
        if self.delta:
            y = y - train[self.now_col]
        est = self._build().fit(train[self.columns], y)
        self.est = getattr(est, "best_estimator_", est)
        return self

    def predict(self, df):
        X = df[self.columns]
        if self.kind == "classification":
            return self.est.predict_proba(X)[:, 1]
        values = self.est.predict(X)
        if self.delta:
            values = values + df[self.now_col].to_numpy(dtype=float)
        return clip(self.target, values)


def fourier_exog(index):
    """Deterministic regressors (constant + daily and yearly harmonics), known for any future time."""
    local = index.tz_convert("Asia/Karachi")
    cols = [np.ones(len(index))]
    for k in (1, 2, 3):
        cols += [np.sin(2 * np.pi * k * local.hour / 24), np.cos(2 * np.pi * k * local.hour / 24)]
    cols += [np.sin(2 * np.pi * local.dayofyear / 365.25), np.cos(2 * np.pi * local.dayofyear / 365.25)]
    return np.column_stack(cols).astype(float)


class Sarimax(Model):
    """ARMA(2,1) errors around Fourier terms. Fitted on all training data by default:
    the yearly harmonics cannot be estimated from less than a year and extrapolate badly otherwise."""
    family = "statistical"
    name = "sarimax"

    def __init__(self, target, window_days=None):
        super().__init__(target)
        self.window_days = window_days

    def _series(self, df):
        y = df[self.now_col].astype(float)
        if self.kind == "classification":
            y = (y >= 0.1).astype(float)
        return y

    def _model(self, y, exog):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(y, exog=exog, order=(2, 0, 1), trend="n")

    def fit(self, train):
        tail = train.iloc[-24 * self.window_days:] if self.window_days else train
        res = self._model(self._series(tail).to_numpy(), fourier_exog(tail.index)).fit(disp=False, maxiter=100)
        self.params = np.asarray(res.params)
        return self

    def predict(self, df):
        """Filter the series once, then roll each origin's state 24 steps forward."""
        exog = fourier_exog(df.index)
        model = self._model(self._series(df).to_numpy(), exog)
        state = model.filter(self.params).filtered_state                  # (k_states, n)
        design = model.ssm["design"].reshape(1, state.shape[0])
        transition = model.ssm["transition"].reshape(state.shape[0], state.shape[0])
        ahead = design @ np.linalg.matrix_power(transition, HORIZON_H)
        beta = self.params[:exog.shape[1]]
        future = fourier_exog(df.index + pd.Timedelta(hours=HORIZON_H))
        return clip(self.target, future @ beta + (ahead @ state).ravel())


SEQ_COLUMNS = ["temperature_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_kmh",
               "wind_u", "wind_v", "aqi", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
SEQ_LEN = 48


def _network(hidden):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(len(SEQ_COLUMNS), hidden, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1]).squeeze(-1)

    return Net()


class Lstm(Model):
    """One-layer LSTM over the previous 48 hours. Weights are stored as numpy so the pickle is portable."""
    family = "deep_learning"
    name = "lstm"

    def __init__(self, target, epochs=15, hidden=48):
        super().__init__(target)
        self.epochs, self.hidden = epochs, hidden

    def _windows(self, df):
        x = df[SEQ_COLUMNS].to_numpy(dtype=np.float32)
        x = np.nan_to_num((x - self.x_mean) / self.x_std).astype(np.float32)
        return np.lib.stride_tricks.sliding_window_view(x, SEQ_LEN, axis=0).transpose(0, 2, 1)

    def fit(self, train):
        import torch

        torch.manual_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = train[SEQ_COLUMNS].to_numpy(dtype=np.float32)
        self.x_mean, self.x_std = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-6
        y = train[self.y_col].to_numpy(dtype=np.float32)[SEQ_LEN - 1:]
        classify = self.kind == "classification"
        self.y_mean, self.y_std = (0.0, 1.0) if classify else (float(y.mean()), float(y.std() + 1e-6))
        y = (y - self.y_mean) / self.y_std
        windows = self._windows(train)
        cut = int(len(y) * 0.9)                      # last 10% of TRAIN for early stopping
        xt = torch.from_numpy(np.ascontiguousarray(windows[:cut - HORIZON_H]))
        yt = torch.from_numpy(y[:cut - HORIZON_H])
        xv = torch.from_numpy(np.ascontiguousarray(windows[cut:])).to(device)
        yv = torch.from_numpy(y[cut:]).to(device)
        net = _network(self.hidden).to(device)
        optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss() if classify else torch.nn.MSELoss()
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            net.train()
            for batch in torch.randperm(len(yt)).split(256):
                optimiser.zero_grad()
                loss_fn(net(xt[batch].to(device)), yt[batch].to(device)).backward()
                optimiser.step()
            net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(net(xv), yv))
            if val_loss < best - 1e-5:
                best, bad = val_loss, 0
                best_state = {k: v.cpu().numpy().copy() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break
        self.state = best_state
        return self

    def predict(self, df):
        import torch

        out = np.full(len(df), np.nan)
        if len(df) < SEQ_LEN:
            return out
        net = _network(self.hidden)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state.items()})
        net.eval()
        windows = torch.from_numpy(np.ascontiguousarray(self._windows(df)))
        with torch.no_grad():
            raw = torch.cat([net(b) for b in windows.split(2048)]).numpy()
        if self.kind == "classification":
            raw = 1 / (1 + np.exp(-raw))
        out[SEQ_LEN - 1:] = clip(self.target, raw * self.y_std + self.y_mean)
        return out


def candidates(target, mode="full"):
    """mode: 'full' (Colab), 'ci' (smaller, for GitHub Actions) or 'smoke' (quick wiring test)."""
    fast = mode != "full"
    models = [Naive(target), SklearnModel(target, "ridge", fast), SklearnModel(target, "random_forest", fast),
              Sarimax(target, window_days={"full": None, "ci": 400, "smoke": 30}[mode]),
              Lstm(target, epochs={"full": 15, "ci": 6, "smoke": 1}[mode])]
    if TARGETS[target][2] == "regression":
        models += [SklearnModel(target, name, fast, delta=True) for name in ("ridge", "random_forest")]
    return models
