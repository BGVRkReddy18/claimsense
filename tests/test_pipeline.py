import pandas as pd
import pytest

from claims_intel.data.generate import generate, write
from claims_intel.data.pipeline import build, load_features


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    root = tmp_path_factory.mktemp("claims")
    write(generate(n_claims=8_000, n_patients=1_500, n_providers=40, seed=3), root / "raw")
    build(root / "raw", root / "claims.duckdb")
    return load_features(root / "claims.duckdb")


def test_one_row_per_claim(features):
    assert features["claim_id"].is_unique


def test_history_ignores_outcomes_not_yet_known(features):
    """Provider history may only count claims submitted at least 31 days earlier."""
    df = features.assign(submission_date=pd.to_datetime(features["submission_date"]))
    row = df[df["provider_prior_claims"] > 0].sample(1, random_state=0).iloc[0]
    same = df[df["provider_id"] == row["provider_id"]]
    cutoff = row["submission_date"] - pd.Timedelta(days=31)
    known = same[same["submission_date"] <= cutoff]
    assert row["provider_prior_claims"] == len(known)
    assert row["provider_prior_denial_rate"] == pytest.approx(known["denied"].mean())


def test_resubmissions_flagged_as_duplicates(features):
    dups = features[features["potential_duplicate"]]
    assert len(dups) > 0
    assert dups["denied"].mean() > 0.9
