"""Train a logistic-regression baseline and a LightGBM denial-risk model, then explain it with SHAP."""
from __future__ import annotations

import json
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from claims_intel.config import ARTIFACTS_DIR, TRAIN_END, VALID_END
from claims_intel.data.pipeline import load_features
from claims_intel.models.evaluate import metrics
from claims_intel.models.features import BOOLEAN, CATEGORICAL, NUMERIC, TARGET, fit_categories, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = pd.to_datetime(df["submission_date"])
    return df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)], df[d >= VALID_END]


def train_baseline(X: pd.DataFrame, y: pd.Series):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC + BOOLEAN),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=2000))
    return model.fit(X.assign(**{c: X[c].astype(str) for c in CATEGORICAL}), y)


def baseline_predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X.assign(**{c: X[c].astype(str) for c in CATEGORICAL}))[:, 1]


def train_lgbm(X_tr, y_tr, X_va, y_va) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        verbose=-1,
        random_state=42,
    )
    model.fit(
        X_tr, y_tr,
        eval_X=(X_va,),
        eval_y=(y_va,),
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def explain(model: lgb.LGBMClassifier, X: pd.DataFrame, out_dir) -> pd.DataFrame:
    import shap

    sample = X.sample(min(3000, len(X)), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # shap notes its LightGBM output format; handled below
        values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):  # one array per class
        values = values[1]
    importance = (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
    )
    importance.to_csv(out_dir / "shap_importance.csv", index=False)
    shap.summary_plot(values, sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150)
    plt.close()
    return importance


def monthly_auc(df: pd.DataFrame, p: np.ndarray, min_claims: int = 500) -> list[dict]:
    """AUC per service month; months with few claims (late stragglers) are skipped as noise."""
    from sklearn.metrics import roc_auc_score

    frame = pd.DataFrame({
        "month": pd.to_datetime(df["service_date"]).dt.strftime("%Y-%m").to_numpy(),
        "y": df[TARGET].to_numpy(),
        "p": p,
    })
    return [
        {"month": m, "n": len(g), "denial_rate": float(g["y"].mean()), "roc_auc": float(roc_auc_score(g["y"], g["p"]))}
        for m, g in frame.groupby("month")
        if len(g) >= min_claims
    ]


def main() -> None:
    out = ARTIFACTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = load_features()
    train, valid, test = split(df)
    print(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,}")

    categories = fit_categories(train)
    X_tr, X_va, X_te = (prepare(d, categories) for d in (train, valid, test))
    y_tr, y_va, y_te = (d[TARGET].to_numpy() for d in (train, valid, test))

    baseline = train_baseline(X_tr, y_tr)
    p_base = baseline_predict(baseline, X_te)

    lgbm = train_lgbm(X_tr, y_tr, X_va, y_va)
    p_lgbm = lgbm.predict_proba(X_te)[:, 1]

    # Single-claim latency, as an API would see it.
    one = X_te.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(200):
        lgbm.predict_proba(one)
    latency_ms = (time.perf_counter() - t0) / 200 * 1000

    billed = test["billed_amount"].to_numpy()
    report = {
        "split": {"train_end": TRAIN_END, "valid_end": VALID_END,
                  "n_train": len(train), "n_valid": len(valid), "n_test": len(test)},
        "baseline_logreg": metrics(y_te, p_base, billed),
        "lightgbm": metrics(y_te, p_lgbm, billed),
        "lightgbm_best_iteration": int(lgbm.best_iteration_),
        "lightgbm_single_claim_latency_ms": round(latency_ms, 2),
        "lightgbm_monthly_test_auc": monthly_auc(test, p_lgbm),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump({"model": lgbm, "categories": categories}, out / "denial_model.joblib")
    joblib.dump(baseline, out / "baseline_model.joblib")

    importance = explain(lgbm, X_te, out)

    for name in ("baseline_logreg", "lightgbm"):
        m = report[name]
        print(f"{name:16s} AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} | "
              f"recall@10% {m['recall_at_10pct']:.1%} | precision@10% {m['precision_at_10pct']:.1%} | "
              f"denied $ caught@10% {m['denied_dollars_caught_at_10pct']:.1%}")
    print(f"latency {latency_ms:.2f} ms/claim")
    print("top SHAP features:\n" + importance.head(10).to_string(index=False))
    print("monthly test AUC:")
    for r in report["lightgbm_monthly_test_auc"]:
        print(f"  {r['month']}  n={r['n']:5d}  denial={r['denial_rate']:.1%}  auc={r['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
