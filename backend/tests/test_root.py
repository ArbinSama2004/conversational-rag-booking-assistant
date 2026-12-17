from fastapi.testclient import TestClient


def test_root_redirects_to_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_root_ends_up_on_the_docs_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()
