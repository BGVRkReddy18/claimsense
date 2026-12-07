import pandas as pd
import pytest

from claims_intel.data.generate import generate
from claims_intel.data.reference import DENIAL_CODES


@pytest.fixture(scope="module")
def tables():
    return generate(n_claims=20_000, n_patients=4_000, n_providers=100, seed=7)


def test_same_seed_gives_same_data():
    a = generate(n_claims=2_000, n_patients=500, n_providers=20, seed=1)["remits"]
    b = generate(n_claims=2_000, n_patients=500, n_providers=20, seed=1)["remits"]
    pd.testing.assert_frame_equal(a, b)


def test_denial_rate_is_realistic(tables):
    rate = (tables["remits"]["status"] == "denied").mean()
    assert 0.08 < rate < 0.25


def test_denials_use_known_codes_and_pay_nothing(tables):
    r = tables["remits"]
    denied = r[r["status"] == "denied"]
    assert set(denied["denial_reason_code"]) <= set(DENIAL_CODES)
    assert (denied["paid_amount"] == 0).all()
    assert r.loc[r["status"] == "paid", "denial_reason_code"].isna().all()


def test_dates_are_ordered(tables):
    c, r = tables["claims"], tables["remits"]
    assert (pd.to_datetime(c["submission_date"]) >= pd.to_datetime(c["service_date"])).all()
    assert (pd.to_datetime(r["adjudication_date"]) > pd.to_datetime(c["submission_date"])).all()


def test_late_claims_are_denied_more(tables):
    c = tables["claims"].merge(tables["payers"], on="payer_id").merge(tables["remits"], on="claim_id")
    late = (pd.to_datetime(c["submission_date"]) - pd.to_datetime(c["service_date"])).dt.days > c["timely_filing_days"]
    assert (c.loc[late, "status"] == "denied").mean() > 0.9
