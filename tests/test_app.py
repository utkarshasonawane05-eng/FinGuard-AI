
import pytest
from app import app


@pytest.fixture
def client():

    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


# Test 1: Home page
def test_home(client):
    response = client.get("/")
    assert response.status_code == 200


# Test 2: Dashboard page
def test_dashboard(client):
    response = client.get("/dashboard")
    assert response.status_code == 200


# Test 3: Prediction page
def test_predict_page(client):
    response = client.get("/predict")
    assert response.status_code == 200


# Test 4: History page
def test_history_page(client):
    response = client.get("/history")
    assert response.status_code == 200


# Test 5: Reports page
def test_reports_page(client):
    response = client.get("/reports")
    assert response.status_code == 200


# Test 6: System health
def test_health_api(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json()["status"] == "success"


# Test 7: Dashboard API
def test_dashboard_api(client):
    response = client.get("/api/dashboard")

    assert response.status_code == 200
    assert response.is_json
    assert "total_transactions" in response.get_json()


# Test 8: Transaction history API
def test_history_api(client):
    response = client.get("/api/history")

    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


# Test 9: Alerts API
def test_alerts_api(client):
    response = client.get("/api/alerts")

    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


# Test 10: Risk distribution API
def test_risk_distribution(client):
    response = client.get("/api/risk-distribution")

    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


# Test 11: Invalid prediction request
def test_invalid_prediction(client):
    response = client.post(
        "/api/predict",
        json={"Amount": -100}
    )

    assert response.status_code == 400


# Test 12: Missing CSV file
def test_missing_csv(client):
    response = client.post(
        "/api/bulk-predict"
    )

    assert response.status_code == 400


# Test 13: Model performance API
def test_model_performance_api(client):
    response = client.get(
        "/api/model-performance"
    )

    assert response.status_code == 200
    assert response.is_json


# Test 14: Invalid route
def test_invalid_route(client):
    response = client.get("/invalid-page")

    assert response.status_code == 404


# Test 15: Invalid report filename
def test_invalid_report(client):
    response = client.get(
        "/api/reports/invalid.csv"
    )

    assert response.status_code == 404
