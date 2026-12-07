"""Tests for the REST API endpoints (offline: fake LLM and embeddings)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.graph import prompts
from app.main import create_app
from tests.conftest import DEFAULT_ANSWER, ScriptedChatModel, make_pdf, parse_sse

PHYSICS = b"The sky is blue due to Rayleigh scattering.\n\nSunsets are red."


def upload(client: TestClient, *files: tuple[str, bytes]):
    return client.post(
        "/upload",
        files=[("files", (name, content, "application/octet-stream")) for name, content in files],
    )


# ------------------------------------------------------------------ health
def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 0


def test_health_degraded_when_provider_cannot_start(settings: Settings) -> None:
    settings.embedding_provider = "no-such-provider"
    with TestClient(create_app(settings)) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded"
        assert health.json()["detail"]

        query = client.post("/query", json={"question": "hi"})
        assert query.status_code == 503
        assert query.json()["error"] == "service_not_ready"


# ------------------------------------------------------------------ upload
def test_upload_txt_and_list(client: TestClient) -> None:
    response = upload(client, ("physics.txt", PHYSICS))
    assert response.status_code == 201
    body = response.json()
    assert [d["name"] for d in body["uploaded"]] == ["physics.txt"]
    assert body["uploaded"][0]["chunks"] >= 1
    assert body["failed"] == []

    listing = client.get("/documents").json()
    assert [d["name"] for d in listing["documents"]] == ["physics.txt"]
    assert listing["total_chunks"] == body["uploaded"][0]["chunks"]


def test_upload_pdf_records_pages(client: TestClient) -> None:
    pdf = make_pdf(["Page one about printing.", "Page two about Gutenberg."])
    response = upload(client, ("history.pdf", pdf))
    assert response.status_code == 201, response.text
    doc = response.json()["uploaded"][0]
    assert doc["pages"] == 2
    assert doc["chunks"] == 2


def test_upload_markdown(client: TestClient) -> None:
    response = upload(client, ("notes.md", b"# Notes\n\nSome **markdown** content."))
    assert response.status_code == 201


def test_upload_rejects_unsupported_type(client: TestClient) -> None:
    response = upload(client, ("malware.exe", b"MZ..."))
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_file_type"
    assert client.get("/documents").json()["documents"] == []


def test_upload_rejects_empty_file(client: TestClient) -> None:
    response = upload(client, ("empty.txt", b"   \n  "))
    assert response.status_code == 422
    assert response.json()["error"] == "empty_document"


def test_upload_rejects_corrupt_pdf(client: TestClient) -> None:
    response = upload(client, ("broken.pdf", b"this is not a pdf"))
    assert response.status_code == 422
    assert response.json()["error"] == "document_parse_error"


def test_upload_rejects_oversized_file(client: TestClient) -> None:
    response = upload(client, ("big.txt", b"a" * (1024 * 1024 + 1)))
    assert response.status_code == 413


def test_upload_partial_failure_reports_per_file(client: TestClient) -> None:
    response = upload(client, ("good.txt", PHYSICS), ("empty.txt", b""))
    assert response.status_code == 201
    body = response.json()
    assert [d["name"] for d in body["uploaded"]] == ["good.txt"]
    assert [f["filename"] for f in body["failed"]] == ["empty.txt"]


def test_reupload_replaces_document(client: TestClient) -> None:
    first = upload(client, ("physics.txt", PHYSICS)).json()["uploaded"][0]["chunks"]
    upload(client, ("physics.txt", PHYSICS))
    listing = client.get("/documents").json()
    assert len(listing["documents"]) == 1
    assert listing["total_chunks"] == first


def test_failed_reupload_keeps_original(client: TestClient, settings: Settings) -> None:
    upload(client, ("physics.txt", PHYSICS))
    assert upload(client, ("physics.txt", b"")).status_code == 422
    assert (settings.uploads_dir / "physics.txt").read_bytes() == PHYSICS
    assert len(client.get("/documents").json()["documents"]) == 1


def test_index_persists_across_restarts(
    settings: Settings, fake_llm: ScriptedChatModel, embeddings: DeterministicFakeEmbedding
) -> None:
    with TestClient(create_app(settings, llm=fake_llm, embeddings=embeddings)) as client:
        upload(client, ("physics.txt", PHYSICS))

    with TestClient(create_app(settings, llm=fake_llm, embeddings=embeddings)) as client:
        names = [d["name"] for d in client.get("/documents").json()["documents"]]
        assert names == ["physics.txt"]
        assert client.post("/query", json={"question": "Why blue?"}).json()["sources"]


# ------------------------------------------------------------------ delete
def test_delete_document(client: TestClient, settings: Settings) -> None:
    upload(client, ("physics.txt", PHYSICS), ("notes.md", b"# Notes\nhello"))

    response = client.delete("/documents/physics.txt")
    assert response.status_code == 200
    assert response.json()["deleted"] == "physics.txt"
    assert response.json()["chunks_removed"] >= 1
    assert not (settings.uploads_dir / "physics.txt").exists()
    assert [d["name"] for d in client.get("/documents").json()["documents"]] == ["notes.md"]

    assert client.delete("/documents/physics.txt").status_code == 404


def test_delete_last_document_empties_index(client: TestClient) -> None:
    upload(client, ("physics.txt", PHYSICS))
    client.delete("/documents/physics.txt")
    assert client.get("/documents").json() == {"documents": [], "total_chunks": 0}
    answer = client.post("/query", json={"question": "Why blue?"}).json()["answer"]
    assert answer == prompts.NO_DOCUMENTS_ANSWER


# ------------------------------------------------------------------- query
def test_query_with_empty_index(client: TestClient) -> None:
    response = client.post("/query", json={"question": "What's in my docs?", "session_id": "s1"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == prompts.NO_DOCUMENTS_ANSWER
    assert body["sources"] == []
    assert body["session_id"] == "s1"


def test_query_returns_answer_and_sources(client: TestClient) -> None:
    upload(client, ("physics.txt", PHYSICS))
    response = client.post("/query", json={"question": "Why is the sky blue?", "session_id": "s1"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == DEFAULT_ANSWER
    assert body["query_type"] == "retrieval"
    assert body["sources"][0]["source"] == "physics.txt"
    assert body["sources"][0]["page"] is None


def test_query_generates_session_id_when_missing(client: TestClient) -> None:
    body = client.post("/query", json={"question": "hello"}).json()
    assert len(body["session_id"]) == 32


def test_query_validation_errors(client: TestClient) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert (
        client.post("/query", json={"question": "hi", "session_id": "bad id!"}).status_code == 422
    )


def test_query_llm_failure_returns_502(client: TestClient, fake_llm: ScriptedChatModel) -> None:
    upload(client, ("physics.txt", PHYSICS))
    fake_llm.failing.add("rag")
    response = client.post("/query", json={"question": "Why is the sky blue?"})
    assert response.status_code == 502
    assert response.json()["error"] == "llm_provider_error"


def test_session_memory_and_reset(client: TestClient, fake_llm: ScriptedChatModel) -> None:
    upload(client, ("physics.txt", PHYSICS))
    client.post("/query", json={"question": "Why is the sky blue?", "session_id": "mem"})
    fake_llm.calls.clear()
    client.post("/query", json={"question": "And sunsets?", "session_id": "mem"})
    assert "condense" in fake_llm.stages(), "follow-up should use session history"

    assert client.delete("/sessions/mem").status_code == 204
    fake_llm.calls.clear()
    client.post("/query", json={"question": "And sunsets?", "session_id": "mem"})
    assert "condense" not in fake_llm.stages(), "history should be gone after reset"


# ------------------------------------------------------------------ stream
def test_stream_emits_tokens_sources_done(client: TestClient) -> None:
    upload(client, ("physics.txt", PHYSICS))
    with client.stream(
        "POST", "/query/stream", json={"question": "Why is the sky blue?", "session_id": "st"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.read().decode())

    names = [name for name, _ in events]
    tokens = [data["content"] for name, data in events if name == "token"]
    assert len(tokens) > 1, "answer should arrive token by token"
    assert "".join(tokens) == DEFAULT_ANSWER
    assert names[-2:] == ["sources", "done"]
    assert events[-2][1]["sources"][0]["source"] == "physics.txt"
    assert events[-1][1] == {"session_id": "st", "query_type": "retrieval"}


def test_stream_canned_answer_on_empty_index(client: TestClient) -> None:
    with client.stream("POST", "/query/stream", json={"question": "anything?"}) as response:
        events = parse_sse(response.read().decode())
    tokens = [data["content"] for name, data in events if name == "token"]
    assert tokens == [prompts.NO_DOCUMENTS_ANSWER]


def test_stream_reports_llm_failure_as_error_event(
    client: TestClient, fake_llm: ScriptedChatModel
) -> None:
    upload(client, ("physics.txt", PHYSICS))
    fake_llm.failing.add("rag")
    with client.stream(
        "POST", "/query/stream", json={"question": "Why is the sky blue?"}
    ) as response:
        events = parse_sse(response.read().decode())
    assert events[-1][0] == "error"
    assert events[-1][1]["error"] == "llm_provider_error"


# ---------------------------------------------------------------------- ui
def test_root_serves_chat_ui(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "AI Research Assistant" in response.text
    assert "/query/stream" in response.text
