# AI Research Assistant

A RAG (retrieval-augmented generation) question-answering service. Upload PDF, TXT or Markdown documents, then ask questions about them. A **LangGraph** agent decides how to handle each question, retrieves relevant chunks from a local **FAISS** index, filters out irrelevant ones, rewrites the search when nothing useful turns up, and answers with **source citations** (file name + page). It is served through **FastAPI** and supports streaming answers over Server-Sent Events.

- **Claude on AWS Bedrock.** By default, answers come from **Claude Sonnet** (`us.anthropic.claude-sonnet-5`) through the Bedrock Converse API, and embeddings from **Amazon Titan Text Embeddings v2**. Other providers (the direct Anthropic API, OpenAI, Ollama, …) work through LangChain's `init_chat_model` / `init_embeddings`, configured in `.env`.
- **Persistent index.** The FAISS index and a document manifest are saved to `data/` and reloaded on restart.
- **Conversation memory.** Each `session_id` has its own LangGraph checkpointed thread, so follow-up questions ("what about the second one?") are resolved against the history.
- **Robust.** Bad file types, empty or corrupt files, oversized uploads, an empty index and LLM/API failures all return clear errors.

---

## Agent flow

```mermaid
flowchart TD
    START([START]) --> classify_query
    classify_query{{classify_query<br/><i>retrieval / summary / chat</i>}}
    classify_query -- "chat, or index empty" --> generate
    classify_query -- "retrieval / summary" --> retrieve
    retrieve[retrieve<br/><i>top-k from FAISS</i>]
    retrieve -- summary --> generate
    retrieve -- retrieval --> grade_documents
    grade_documents{{grade_documents<br/><i>LLM relevance check per chunk</i>}}
    grade_documents -- "relevant chunks" --> generate
    grade_documents -- "none relevant & retries < 2" --> rewrite_query
    grade_documents -- "none relevant & retries exhausted" --> generate
    rewrite_query[rewrite_query<br/><i>rephrase search, retries += 1</i>] --> retrieve
    generate[generate<br/><i>answer from context + cite sources</i>] --> END([END])
```

| Node | What it does |
|---|---|
| `classify_query` | Asks the LLM to label the message `retrieval`, `summary` or `chat`. For follow-ups it also rewrites the question into a standalone one using the session history. If the question names an uploaded file (e.g. "summarize report.pdf"), retrieval is restricted to that file. |
| `retrieve` | Embeds the search query and fetches the top `RETRIEVAL_K` chunks (`SUMMARY_K` for summaries) from FAISS. |
| `grade_documents` | Grades each chunk concurrently with a yes/no LLM call and drops irrelevant ones. If grading fails, the chunk is kept. |
| `rewrite_query` | Rephrases the search query when no chunk survived grading, up to `MAX_QUERY_REWRITES` (default 2) times. |
| `generate` | Answers **only** from the retrieved context and cites `[file, p. N]`. Chat messages get a direct reply. If no context was found, it returns a fixed "not found" answer rather than letting the model guess. |

The graph uses a typed `AgentState` (`TypedDict`, see [app/graph/state.py](app/graph/state.py)). Routing lives in three pure functions (`route_after_classify`, `route_after_retrieve`, `route_after_grading`), each unit-tested.

---

## Project structure

```
app/
  main.py           FastAPI app factory, routes, error handlers
  config.py         Settings loaded from .env (pydantic-settings)
  exceptions.py     Domain errors mapped to HTTP status codes
  providers.py      Chat model + embeddings factories (provider-agnostic)
  ingestion.py      Validate, save, load (PDF/TXT/MD) and split files
  vectorstore.py    FAISS load/save/add/delete/search + document manifest
  schemas.py        Pydantic request/response models
  static/index.html Single-page chat UI served at /
  graph/
    state.py        AgentState TypedDict
    prompts.py      Prompt templates
    nodes.py        Node functions + routing functions
    workflow.py     Graph wiring, checkpointer, ResearchAgent facade
tests/
  conftest.py       Offline fakes: scripted chat model, fake embeddings, PDF builder
  test_api.py       Endpoint tests
  test_graph.py     Routing, helper and end-to-end graph path tests
data/               Uploaded files + FAISS index (created at runtime)
```

---

## Setup

Requires **Python 3.11+**.

```bash
cd ai-research-assistant
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # or requirements.txt for runtime only

cp .env.example .env                     # then set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
```

### AWS Bedrock access

The IAM identity behind the keys needs `bedrock:InvokeModel` (and `bedrock:InvokeModelWithResponseStream` for streaming) on:

- the chat model's inference profile, `us.anthropic.claude-sonnet-5` by default, and
- the embedding model, `amazon.titan-embed-text-v2:0`.

If you leave the keys unset, boto3's default chain is used (`AWS_PROFILE`, `~/.aws/credentials`, an instance role). Explicit keys in `.env` take precedence over an `AWS_PROFILE` set in your shell.

To check access, run `aws bedrock-runtime converse --model-id us.anthropic.claude-sonnet-5 --messages '[{"role":"user","content":[{"text":"hi"}]}]'`.

To use **Claude Sonnet 5.5**, set `LLM_MODEL=us.anthropic.claude-sonnet-5-5` once your IAM policy allows that inference profile.

### Configuration

Every setting can be set in `.env` or as an environment variable. See [.env.example](.env.example) for the full list.

| Variable | Default | Notes |
|---|---|---|
| `AWS_REGION` / `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | `us-east-1` / unset / unset | Bedrock region and credentials. Unset keys mean boto3's default chain. |
| `LLM_PROVIDER` / `LLM_MODEL` | `bedrock_converse` / `us.anthropic.claude-sonnet-5` | Any `init_chat_model` provider. Install its package (e.g. `langchain-anthropic`). |
| `LLM_EFFORT` | unset (model default) | Claude effort: `low`, `medium`, `high`, `xhigh` or `max`. Trades thinking depth and tokens for speed and cost. |
| `LLM_MAX_TOKENS` | `16000` | Output cap per LLM call. |
| `LLM_TEMPERATURE` | unset | Leave unset for current Claude models: they reject sampling parameters. |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `bedrock` / `amazon.titan-embed-text-v2:0` | Changing this invalidates the index: delete `data/faiss_index` and re-upload. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | `RecursiveCharacterTextSplitter` settings. |
| `RETRIEVAL_K` / `SUMMARY_K` | `4` / `12` | Chunks fetched per retrieval / per summary. |
| `MAX_QUERY_REWRITES` | `2` | Retries when nothing relevant is found. |
| `HISTORY_MESSAGES` | `10` | Past messages sent to the LLM for context. |
| `MAX_UPLOAD_MB` | `20` | Per-file upload limit. |
| `DATA_DIR` | `<project>/data` | Uploads and the FAISS index. |

Example: use the direct Anthropic API instead of Bedrock for answers, and keep Titan for embeddings.

```bash
pip install langchain-anthropic
# .env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Running

```bash
uvicorn app.main:app --reload
```

Open **<http://localhost:8000>** for the chat UI. It lets you drag and drop files to upload, lists your documents with delete buttons, and streams answers with clickable sources. The UI is a single file, `app/static/index.html`, with no build step. Each page load starts a new conversation.

Interactive API docs are at <http://localhost:8000/docs>.

If the provider can't be initialised (for example, missing AWS credentials), the server still starts. `/health` then returns `503` with the reason, and the other endpoints return `503 service_not_ready`.

> Run a **single worker**. The FAISS index and the conversation memory live in process. See [Production notes](#production-notes).

### Docker

```bash
docker build -t ai-research-assistant .
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" ai-research-assistant
```

---

## API

### `POST /upload`: ingest documents

Accepts one or more files in the `files` form field. Re-uploading a file with the same name replaces the old version.

```bash
curl -F "files=@paper.pdf" -F "files=@notes.md" http://localhost:8000/upload
```

```json
{
  "uploaded": [
    {"name": "paper.pdf", "chunks": 42, "pages": 12, "size_bytes": 318233, "uploaded_at": "2026-12-07T10:15:02+00:00"},
    {"name": "notes.md",  "chunks": 3,  "pages": null, "size_bytes": 2210, "uploaded_at": "2026-12-07T10:15:03+00:00"}
  ],
  "failed": []
}
```

If some files fail and others succeed, the failures are listed in `failed`. If every file fails, the first error is returned with its status code.

### `POST /query`: ask a question

`session_id` is optional. Reuse it to keep conversation context. If you omit it, a new id is generated and returned.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What dataset did the authors evaluate on?", "session_id": "alice"}'
```

```json
{
  "answer": "They evaluated on the MS MARCO passage ranking dataset [paper.pdf, p. 6].",
  "sources": [
    {"source": "paper.pdf", "page": 6, "snippet": "We evaluate on the MS MARCO passage ranking dataset, which…"}
  ],
  "session_id": "alice",
  "query_type": "retrieval"
}
```

Follow-up questions in the same session are resolved against the history:

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "How large is it?", "session_id": "alice"}'
```

### `POST /query/stream`: stream the answer (SSE)

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize paper.pdf", "session_id": "alice"}'
```

```
event: token
data: {"content": "The"}

event: token
data: {"content": " paper"}

...

event: sources
data: {"sources": [{"source": "paper.pdf", "page": 1, "snippet": "…"}]}

event: done
data: {"session_id": "alice", "query_type": "summary"}
```

Only tokens from the final `generate` step are streamed. The internal classify, grade and rewrite calls are not. Once streaming has started the HTTP status is already `200`, so failures arrive as an `event: error` frame with `{"error", "detail"}`.

### `GET /documents`: list ingested documents

```bash
curl http://localhost:8000/documents
```

```json
{"documents": [{"name": "paper.pdf", "chunks": 42, "pages": 12, "size_bytes": 318233, "uploaded_at": "…"}], "total_chunks": 42}
```

### `DELETE /documents/{name}`: remove a document

```bash
curl -X DELETE http://localhost:8000/documents/paper.pdf
# {"deleted": "paper.pdf", "chunks_removed": 42}
```

### `DELETE /sessions/{session_id}`: forget a conversation

```bash
curl -X DELETE http://localhost:8000/sessions/alice     # 204 No Content
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status": "ok", "documents": 2, "chunks": 45, "llm_provider": "bedrock_converse", "llm_model": "us.anthropic.claude-sonnet-5", "detail": null}
```

### Errors

Every handled error returns `{"error": "<code>", "detail": "<message>"}`:

| Status | `error` | When |
|---|---|---|
| 404 | `document_not_found` | Deleting a document that isn't indexed |
| 413 | `file_too_large` | Upload exceeds `MAX_UPLOAD_MB` |
| 415 | `unsupported_file_type` | Anything other than `.pdf`, `.txt`, `.md` |
| 422 | `empty_document` | No extractable text (e.g. a scanned PDF without OCR) |
| 422 | `document_parse_error` | Corrupt or encrypted PDF, binary data in a `.txt` file |
| 422 | (FastAPI validation) | Empty question, malformed `session_id` |
| 502 | `llm_provider_error` | Bedrock or another LLM/embedding API failed (access denied, throttling, timeout, …) |
| 503 | `service_not_ready` | The provider could not be initialised at startup |

Asking a question before any document is uploaded is not an error. The agent answers that there is nothing to search yet.

---

## Tests

The tests run fully offline. No AWS calls are made. A scripted fake chat model replies based on which node is calling it, and deterministic fake embeddings replace the real ones, so no credentials are needed.

```bash
pytest -q
ruff check .
```

- `tests/test_graph.py`: every routing branch, plus end-to-end graph runs that assert the exact node path. Covered paths: chat, retrieval, summary, named-document summary, two rewrites then the fallback answer, a rewrite then success, an empty (declined) answer, empty index, classifier/grader/generator failures, and per-session memory.
- `tests/test_api.py`: upload (PDF/TXT/MD, bad type, empty, corrupt, oversized, partial failure, replace, failed re-upload), persistence across restarts, list/delete, query, LLM failure → 502, sessions, SSE streaming and stream errors, and degraded startup.
- `tests/test_providers.py`: Bedrock wiring. It checks the default models, that no temperature is sent, that effort goes into `output_config`, and that explicit credentials are used when set and the default chain otherwise.

---

## Production notes

- **Conversation memory is in-memory** (`InMemorySaver`) and is lost on restart. For durable memory, pass a persistent checkpointer to `build_graph`. For example, `AsyncSqliteSaver` from `langgraph-checkpoint-sqlite` or `AsyncPostgresSaver` from `langgraph-checkpoint-postgres`.
- **Single process.** FAISS and the checkpointer are per-process. To scale out, move to a server-backed vector store (pgvector, Qdrant, …) and a shared checkpointer. The FAISS code is isolated in `app/vectorstore.py`.
- **Trusted index only.** FAISS persistence uses pickle (`allow_dangerous_deserialization=True`). Never point `DATA_DIR` at an index from an untrusted source.
- **`langchain-community`** is in maintenance mode. It is used only for the FAISS wrapper, in `app/vectorstore.py`.
- **Cost.** Each retrieval question makes about 2 + `RETRIEVAL_K` LLM calls (classify, one grade per chunk, generate), plus one condense call for follow-ups and one call per rewrite. To cut latency and cost, set `LLM_EFFORT=low` (the classify and grade calls are simple) or lower `RETRIEVAL_K`.
- **Refusals.** If Claude declines a request and returns no text, the API returns a fixed "did not produce an answer" message instead of an empty string. Anthropic's server-side refusal fallbacks are not available on Bedrock.
- **Scanned PDFs** need OCR before ingestion. Text extraction uses `pypdf`.
