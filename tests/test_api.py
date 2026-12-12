from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 1,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0, "TotalCharges": 85.0,
}
LOW_RISK = {**HIGH_RISK, "tenure": 60, "Contract": "Two year", "InternetService": "DSL",
            "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 45.0, "TotalCharges": 2700.0,
            "OnlineSecurity": "Yes", "TechSupport": "Yes"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_valid_probability():
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    assert 0.0 <= r.json()["churn_probability"] <= 1.0


def test_high_risk_customer_scores_higher_than_low_risk():
    high = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    low = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert high > low


def test_invalid_input_is_rejected():
    r = client.post("/predict", json={**HIGH_RISK, "Contract": "Weekly"})
    assert r.status_code == 422
