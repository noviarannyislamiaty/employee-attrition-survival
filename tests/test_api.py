import pytest
from fastapi.testclient import TestClient

from attrition_survival.api import create_app

LOW = dict(department="Finance", manager_changes=0, pay_vs_band=1.1, overtime=0, promoted_last_2y=1, engagement=4.5)
HIGH = dict(department="Warehouse", manager_changes=3, pay_vs_band=0.85, overtime=1, promoted_last_2y=0, engagement=2.0)


@pytest.fixture(scope="module")
def client(hr_model):
    return TestClient(create_app(hr_model))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_hazard_ratios(client):
    hr = client.get("/model/hazard-ratios").json()
    assert hr["overtime"] > 1 and hr["promoted_last_2y"] < 1


def test_survival_curve_shape(client):
    j = client.post("/survival", json={**LOW, "horizon_months": 24}).json()
    assert len(j["survival"]) == 25 == len(j["months_from_now"])
    assert j["survival"][0] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(j["survival"], j["survival"][1:]))


def test_high_risk_profile_riskier(client):
    lo = client.post("/survival", json=LOW).json()
    hi = client.post("/survival", json=HIGH).json()
    assert hi["p_leave_12m"] > lo["p_leave_12m"]
    assert hi["relative_hazard"] > lo["relative_hazard"]
    assert hi["survival"][12] < lo["survival"][12]


def test_probabilities_match_curve(client):
    j = client.post("/survival", json={**HIGH, "current_tenure_months": 6}).json()
    assert j["p_leave_12m"] == pytest.approx(1 - j["survival"][12], abs=1e-5)
    assert j["p_leave_6m"] == pytest.approx(1 - j["survival"][6], abs=1e-5)


def test_drivers_listed_for_high_risk(client):
    j = client.post("/survival", json=HIGH).json()
    feats = [d["feature"] for d in j["top_risk_drivers"]]
    assert "overtime" in feats or "dept_Warehouse" in feats


@pytest.mark.parametrize("extra", [{"gender": "F"}, {"age": 52}])
def test_protected_attributes_rejected(client, extra):
    assert client.post("/survival", json={**LOW, **extra}).status_code == 422


@pytest.mark.parametrize("bad", [
    {"department": "Marketing"}, {"engagement": 9}, {"overtime": 2},
    {"manager_changes": -1}, {"pay_vs_band": 3.0}, {"horizon_months": 0},
])
def test_validation(client, bad):
    assert client.post("/survival", json={**LOW, **bad}).status_code == 422


def test_missing_field(client):
    body = dict(LOW); body.pop("department")
    assert client.post("/survival", json=body).status_code == 422
