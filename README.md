# rag-drive

Drop a PDF into a Google Drive folder, or upload one in the page. A minute later you can ask questions about it and get answers that cite the page they come from.

Visitors each get a **private space**: the PDFs they upload are only visible and searchable from their own link. The Drive folder's PDFs are shared with everyone as examples.

```mermaid
flowchart LR
    A[Google Drive folder] -->|poll every 60 s<br/>new / changed / deleted| B[Download]
    U[Upload in the page<br/>private space] --> C
    B --> C[Extract text<br/>pypdf, per page]
    C --> D[Tokenise + chunk<br/>tiktoken, 350 tokens, 60 overlap]
    D --> E[Embed<br/>OpenAI text-embedding-3-small]
    E --> F[(Postgres + pgvector<br/>vectors + full-text index)]
    Q[Question] --> G[Hybrid search<br/>vector + keyword, RRF]
    F --> G
    G --> H[LLM<br/>numbered sources]
    H --> R[Answer with sources p. N]
```

| Step | What it does | Why this choice |
|---|---|---|
| Sync | Lists the PDFs in one Drive folder, compares the `md5Checksum` with the database: ingests new files, re-ingests changed ones, deletes removed ones. | Idempotent: run it as often as you like, nothing is processed twice. |
| Extract | `pypdf` text per page, cleaned. | Page numbers are kept all the way to the citations. |
| Tokenise and chunk | Tokenises with the embedding model's own tokenizer (tiktoken for OpenAI), cuts sliding windows of 350 tokens with 60 tokens of overlap. Chunks can span two pages and remember both. | Chunk sizes are measured in the tokens the embedding model actually counts. |
| Embed | `text-embedding-3-small` (1536 dimensions), batched 128 chunks per call. | Cheap (about $0.02 per million tokens), good on French and English, no model to host. |
| Store | `documents` and `chunks` tables; HNSW index on the vectors, GIN index on a generated `tsvector`. Replacing a document is one transaction. | One database for vectors, text search and sync state. |
| Retrieve | Vector search and keyword search, merged with Reciprocal Rank Fusion. Optionally restricted to one PDF. | Vectors catch paraphrases; keywords catch invoice numbers, names and amounts that embeddings blur. |
| Answer | The chunks are numbered `[1]`..`[n]` in the prompt; the model cites them; markers are mapped back to document and pages. | Every claim in the answer points to a passage you can check. |

Errors are handled per stage: an unreadable PDF is recorded as `failed` (and retried only when the file changes), a PDF with no text layer as `empty`; an API or network error during embedding is not recorded, so the next sync retries it.

## Run it

```powershell
cd rag-drive
copy .env.example .env      # set OPENAI_API_KEY; SOURCE=local to try without Google
docker compose up -d --build
```

Open http://localhost:8501, upload a PDF or wait a minute for the Drive sync, and ask. With `SOURCE=local`, drop PDFs in `inbox/` instead of Drive. API docs: http://localhost:8000/docs

## Put it online (HTTPS on your domain)

On any Linux server with Docker (e.g. a Compute Engine `e2-medium`):

1. Point a DNS **A record** (e.g. `rag.example.com`) to the server's IP, and reserve that IP so it doesn't change.
2. Open ports 80 and 443 (`gcloud compute firewall-rules create allow-web --allow tcp:80,tcp:443 --target-tags rag-ui`).
3. Add `DOMAIN=rag.example.com` to `.env`, then:

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.https.yml up -d --build
   ```

[Caddy](https://caddyserver.com/) gets and renews the Let's Encrypt certificate by itself. Only the page is published: the API and the database stay unreachable from outside once port 8501 is closed.

## Google Drive setup

1. In the [Google Cloud console](https://console.cloud.google.com/), pick your project and enable the **Google Drive API** (APIs & Services > Library).
2. Create a service account (IAM & Admin > Service accounts). It needs no role for Drive. Open it > Keys > Add key > JSON, and save the file as `secrets/service_account.json`, or put the whole key on one line in `.env` as `GOOGLE_SERVICE_ACCOUNT_JSON='{...}'` (handy on hosts where mounting a file is awkward).
3. In Google Drive, create a folder, click **Share**, and share it with the service account's e-mail (`...@<project>.iam.gserviceaccount.com`) as **Viewer**.
4. Copy the folder ID from its URL (`https://drive.google.com/drive/folders/<FOLDER_ID>`) into `.env`:

   ```
   SOURCE=drive
   DRIVE_FOLDER_ID=<FOLDER_ID>
   ```

5. `docker compose up -d --build`, then upload a PDF to the folder.

`secrets/` and `.env` are git-ignored. Never commit a key.

## Private spaces

The first visit gives the page a random key in its address (`?space=...`, 128 bits). Everything uploaded from that page is stored under that key:

- the visitor only sees and searches their own PDFs, plus the shared Drive documents (`SHARE_DRIVE_DOCUMENTS=false` hides those);
- the API enforces it, not the page: a search only ever covers the space's documents, even if it asks for another document's ID, and a document can only be deleted from its own space;
- the Drive sync never touches uploads, and uploads are deleted after `UPLOAD_TTL_HOURS` (24 by default).

Anyone with the link can use the space, like an "anyone with the link" share. There are no accounts.

Limits, all in `.env`, protect the OpenAI key once the app is public:

| Setting | Default | |
|---|---|---|
| `MAX_UPLOAD_MB` / `MAX_UPLOAD_PAGES` | 20 / 100 | per file, checked before anything is embedded |
| `MAX_DOCUMENTS_PER_SPACE` | 5 | |
| `QUESTIONS_PER_HOUR` / `UPLOADS_PER_HOUR` | 30 / 10 | per space |
| `TOTAL_QUESTIONS_PER_HOUR` / `TOTAL_UPLOADS_PER_HOUR` | 300 / 60 | for the whole app, since anyone can open a new space |

The page tells visitors that their text is sent to OpenAI. Rate limits are kept in memory, which is right for one API instance; with several, move them to Postgres or Redis.

## Models and backends

Defaults: OpenAI for both embeddings (`text-embedding-3-small`) and answers (`OPENAI_MODEL=gpt-5-mini`). Everything is switchable in `.env`:

| Setting | Options |
|---|---|
| `EMBEDDING_BACKEND` | `openai` (default) · `local`: `intfloat/multilingual-e5-small` on CPU, free, needs `pip install ".[local]"` (PyTorch, ~2 GB) or `docker compose build --build-arg LOCAL_EMBEDDINGS=1` |
| `LLM_BACKEND` | `openai` (default) · `anthropic`: Claude API with native citations (`search_result` blocks quote the exact supporting sentence) · `vertex`: Claude on Vertex AI, billed to your GCP project |

Changing the embedding backend or model changes the vector size: drop the tables (or `docker compose down -v`) and let the sync re-ingest.

For Vertex: enable the Vertex AI API and the Claude model in Model Garden, give the service account the **Vertex AI User** role, and set `LLM_BACKEND=vertex`, `VERTEX_PROJECT_ID`, `VERTEX_REGION=global`. Docker reuses `secrets/service_account.json`.

## API

```powershell
# ask across all PDFs
curl.exe -s localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"Quel est le montant total ?\"}'

# upload into a private space, then ask inside it
curl.exe -s localhost:8000/upload -F workspace=my-space-key-123456 -F "file=@rapport.pdf"
curl.exe -s localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"...\", \"workspace\": \"my-space-key-123456\"}'

# ask about one PDF (IDs from GET /documents)
curl.exe -s localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"...\", \"document_ids\": [3]}'
```

| Route | |
|---|---|
| `POST /ask` | Answer, cited sources (document, pages, passage), retrieved chunks, token usage. Pass `workspace` to search a private space. |
| `POST /upload` | Form fields `workspace` and `file`: indexes a PDF into that private space. |
| `DELETE /documents/{id}?workspace=...` | Deletes an upload from its own space. |
| `POST /retrieve` | Search only, no LLM call: what the model would be given. |
| `GET /documents?workspace=...` | The space's uploads (`mine: true`) and the shared Drive PDFs, with status `ready`, `empty` (no text layer) or `failed` (with the error). |
| `POST /sync` | Sync now instead of waiting for the next poll. |
| `GET /health` | Source and backend configuration, document counts, last sync report. |

## Development

If C: is short on space, put the venv on another drive (here E:).

```powershell
python -m venv E:\rag-drive-cache\venv
E:\rag-drive-cache\venv\Scripts\pip install -e ".[ui,dev]"
E:\rag-drive-cache\venv\Scripts\pytest                         # unit tests, offline
docker compose up -d db
$env:RAG_TEST_DATABASE_URL="postgresql://rag:rag@localhost:5434/rag_test"
E:\rag-drive-cache\venv\Scripts\pytest tests/test_pipeline.py  # end-to-end on pgvector, offline
E:\rag-drive-cache\venv\Scripts\uvicorn rag_drive.api:app --reload
E:\rag-drive-cache\venv\Scripts\streamlit run ui/app.py
E:\rag-drive-cache\venv\Scripts\python -m rag_drive.ingest     # one sync from the command line
```

The pipeline test creates the `rag_test` database itself and fakes the embeddings and the LLM, so it needs no API key.

```
src/rag_drive/
  sources.py     Drive folder (service account) and local folder sources
  pdf.py         text extraction per page
  chunking.py    token windows with overlap, page tracking
  embeddings.py  OpenAI (tiktoken) and local (sentence-transformers) backends
  store.py       schema, transactional replace, hybrid search (RRF)
  ingest.py      sync: new / changed / deleted, error handling
  rag.py         retrieval + answer with citations (OpenAI or Claude)
  api.py         FastAPI + background sync thread
ui/app.py        Streamlit chat
```

## Limits and next steps

- **Scanned PDFs** have no text layer: they are listed as `empty`. Next step: OCR (Tesseract, or Google Document AI with the GCP credits).
- **Polling** every minute is simple and needs no public URL. With a deployment on Cloud Run, Drive push notifications (`changes.watch`) can replace it.
- **Questions are independent**: the chat doesn't rewrite follow-ups ("and the second one?") into standalone queries yet.
- **No evaluation set yet**: a set of question / expected-page pairs would measure retrieval (hit rate, MRR) and answer faithfulness, and show what chunk size or hybrid search actually gain.
