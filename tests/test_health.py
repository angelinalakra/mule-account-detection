
import pytest
from unittest.mock import MagicMock
import app as flask_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        flask_app.engine,
        "get_available_models",
        lambda: ["random_forest"]
    )
    monkeypatch.setattr(
        flask_app.engine,
        "get_comparison",
        lambda: {}
    )

    flask_app.app.config["TESTING"] = True

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_health_endpoint_returns_200(client):
    response = client.get("/health")

    assert response.status_code == 200


def test_health_endpoint_returns_healthy_status(client):
    response = client.get("/health")

    data = response.get_json()

    assert data["status"] == "healthy"
    assert "models_loaded" in data
    assert "features_expected" in data
