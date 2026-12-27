"""Health check and Swagger/OpenAPI surface tests."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_returns_fixed_status(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_documents_only_approved_endpoints(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert set(schema["paths"]) == {"/health", "/api/v1/ingestion/documents"}
    assert "get" in schema["paths"]["/health"]
    operation = schema["paths"]["/api/v1/ingestion/documents"]["post"]
    assert "get" not in schema["paths"]["/api/v1/ingestion/documents"]
    body_schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    ref = body_schema["$ref"].split("/")[-1]
    request_schema = schema["components"]["schemas"][ref]
    assert set(request_schema["properties"]) == {"file"}
    assert set(request_schema.get("required", [])) == {"file"}


def test_swagger_ui_is_available(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
