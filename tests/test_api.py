from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# Test de la page d'accueil
def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()
    assert "model" in response.json()


# Test de l'etat du serveur
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# Test d'une prediction valide
def test_predict():
    data = {
        "age": 35,
        "income": 5000,
        "loan_amount": 20000,
        "credit_history": 5,
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["risk"] in ["High risk", "Low risk"]
    assert 0 <= result["confidence"] <= 1
    assert "model" in result


# Test des donnees manquantes
def test_missing_features():
    data = {
        "age": 35,
        "income": 5000,
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422


# Test des donnees invalides
def test_invalid_features():
    data = {
        "age": -10,
        "income": 5000,
        "loan_amount": 20000,
        "credit_history": 5,
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422


# Test des metriques Prometheus
def test_metrics():
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
