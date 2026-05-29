"""API tests using FastAPI's TestClient (no real models or LLM calls)."""

from fastapi.testclient import TestClient

from app import api

client = TestClient(api.app)


def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "vector_store_ready" in body
    assert "ingest_status" in body


def test_query_empty_question_returns_400(monkeypatch):
    resp = client.post("/query", json={"question": "   "})
    assert resp.status_code == 400


def test_query_without_vector_store_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_chain", None)
    monkeypatch.setattr(api, "CHROMA_DIR", str(tmp_path / "missing_store"))
    resp = client.post("/query", json={"question": "What does UNDP do?"})
    assert resp.status_code == 503


def test_query_success_with_mocked_chain(monkeypatch):
    monkeypatch.setattr(api, "_chain", object())  # pretend a chain is loaded
    monkeypatch.setattr(
        api,
        "query_agent",
        lambda chain, question: {
            "question": question,
            "answer": "Mocked answer.",
            "sources": ["data/sample.pdf"],
        },
    )
    resp = client.post("/query", json={"question": "What does UNDP do?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Mocked answer."
    assert body["sources"] == ["data/sample.pdf"]
