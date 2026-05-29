"""Unit tests for the RAG agent's pure logic (no network, no models)."""

import pytest

from app import agent


class _FakeDoc:
    def __init__(self, source):
        self.metadata = {"source": source}


class _FakeChain:
    """Stand-in for a RetrievalQA chain so we can test query_agent in isolation."""

    def __init__(self, answer, sources):
        self._answer = answer
        self._sources = sources

    def invoke(self, payload):
        assert "query" in payload
        return {
            "result": self._answer,
            "source_documents": [_FakeDoc(s) for s in self._sources],
        }


def test_query_agent_returns_answer_and_deduped_sorted_sources():
    chain = _FakeChain(
        answer="UNDP supports SDG financing.",
        sources=["data/b.pdf", "data/a.pdf", "data/b.pdf"],
    )

    out = agent.query_agent(chain, "What does UNDP do?")

    assert out["question"] == "What does UNDP do?"
    assert out["answer"] == "UNDP supports SDG financing."
    # Deduplicated and sorted for deterministic output.
    assert out["sources"] == ["data/a.pdf", "data/b.pdf"]


def test_query_agent_handles_missing_sources():
    chain = _FakeChain(answer="No sources here.", sources=[])
    out = agent.query_agent(chain, "anything")
    assert out["sources"] == []


def test_build_vector_store_missing_dir_raises(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        agent.build_vector_store(str(missing))


def test_build_rag_chain_without_key_raises(monkeypatch):
    monkeypatch.setattr(agent, "GROQ_API_KEY", None)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        agent.build_rag_chain(vectordb=object())
