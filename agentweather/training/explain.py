"""SHAP global explanations for the scikit-learn models (the Random Forest of every target,
plus Ridge/logistic when it is the champion). Sequence and statistical models are not SHAP-explained;
the forest on the same target serves as the readable view of which inputs matter."""
from pathlib import Path
import numpy as np
import pandas as pd


def explain(model, sample_df, out_dir, tag, max_rows=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X = sample_df[model.columns].sample(min(max_rows, len(sample_df)), random_state=42)
    *prep, estimator = [step for _, step in model.est.steps]
    Z = X
    for step in prep:
        Z = step.transform(Z)
    Z = pd.DataFrame(np.asarray(Z), columns=model.columns)
    if model.algorithm == "random_forest":
        values = shap.TreeExplainer(estimator).shap_values(Z, check_additivity=False)
    else:
        values = shap.LinearExplainer(estimator, Z).shap_values(Z)
    if isinstance(values, list):          # classifiers: keep the positive class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    importance = pd.Series(np.abs(values).mean(axis=0), index=model.columns).sort_values(ascending=False)
    importance.head(25).to_csv(out_dir / f"shap_{tag}.csv", header=["mean_abs_shap"])
    shap.summary_plot(values, Z, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_{tag}.png", dpi=90)
    plt.close("all")
