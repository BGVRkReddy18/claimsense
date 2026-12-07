"""Model and business metrics for denial prediction."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def metrics(y: np.ndarray, p: np.ndarray, billed: np.ndarray, review_rate: float = 0.10) -> dict:
    """Ranking quality plus what a billing team gains by reviewing the riskiest claims first.

    review_rate: share of claims the team can manually review before submission.
    """
    y, p, billed = map(np.asarray, (y, p, billed))
    k = max(1, int(len(p) * review_rate))
    top = np.argsort(-p)[:k]
    denied_dollars = billed[y == 1].sum()
    return {
        "n": int(len(y)),
        "denial_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        f"precision_at_{int(review_rate * 100)}pct": float(y[top].mean()),
        f"recall_at_{int(review_rate * 100)}pct": float(y[top].sum() / max(1, y.sum())),
        f"denied_dollars_caught_at_{int(review_rate * 100)}pct": float(billed[top][y[top] == 1].sum() / max(1.0, denied_dollars)),
    }
