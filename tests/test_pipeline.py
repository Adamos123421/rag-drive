"""End-to-end test of sync + retrieval + answer on a real Postgres/pgvector.

Embeddings and the LLM are faked, so it runs offline without any API key.
Runs only when RAG_TEST_DATABASE_URL is set; that database is created if missing and
its tables are dropped, so don't point it at the app database:

    docker compose up -d db
    $env:RAG_TEST_DATABASE_URL="postgresql://rag:rag@localhost:5434/rag_test"
    pytest tests/test_pipeline.py
"""

import os
from types import SimpleNamespace as NS

import psycopg
import pytest
from helpers import HashEmbedder, make_pdf
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag_drive.config import Settings
from rag_drive.ingest import Ingestor, ingest_upload
from rag_drive.rag import RagEngine
from rag_drive.sources import LocalFolderSource
from rag_drive.store import Store

DATABASE_URL = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="RAG_TEST_DATABASE_URL not set")

INVOICE = [
    "Facture n° 2026-117 émise par Atelier Dupont le 3 mars 2026.",
    "Montant total à payer : 4 820 euros TTC, à régler par virement avant le 2 avril 2026.",
]
CONTRACT = [
    "Contrat de maintenance. Le prestataire intervient sous 48 heures ouvrées après signalement.",
    "Le contrat est conclu pour une durée de trois ans, renouvelable par tacite reconduction.",
]


def _create_database_if_missing(url: str) -> None:
    params = conninfo_to_dict(url)
    name = params["dbname"]
    with psycopg.connect(make_conninfo(url, dbname="postgres"), autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def _drop_tables() -> None:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents")


@pytest.fixture
def setup(tmp_path):
    _create_database_if_missing(DATABASE_URL)
    _drop_tables()
    settings = Settings(
        _env_file=None, source="local", local_inbox=tmp_path, database_url=DATABASE_URL,
        chunk_tokens=64, chunk_overlap=16, llm_backend="openai",
    )
    embedder = HashEmbedder()
    store = Store(DATABASE_URL, embedder.dim, settings.fts_language)
    ingestor = Ingestor(settings, store, embedder, LocalFolderSource(tmp_path))
    yield settings, store, embedder, ingestor, tmp_path
    store.close()
    _drop_tables()


def test_sync_adds_updates_and_deletes(setup):
    _, store, _, ingestor, inbox = setup
    (inbox / "facture.pdf").write_bytes(make_pdf(INVOICE))
    (inbox / "scan.pdf").write_bytes(make_pdf(["", ""]))
    (inbox / "broken.pdf").write_bytes(b"not a pdf")

    report = ingestor.sync()
    assert sorted(report.added) == ["facture.pdf", "scan.pdf"]
    assert report.failed == ["broken.pdf"]
    statuses = {d["name"]: d["status"] for d in store.list_documents()}
    assert statuses == {"facture.pdf": "ready", "scan.pdf": "empty", "broken.pdf": "failed"}

    assert ingestor.sync().unchanged == 3  # nothing changed, nothing re-ingested

    (inbox / "facture.pdf").write_bytes(make_pdf(INVOICE + ["Annexe : détail des prestations."]))
    (inbox / "scan.pdf").unlink()
    report = ingestor.sync()
    assert report.updated == ["facture.pdf"]
    assert report.deleted == ["local:scan.pdf"]
    doc = next(d for d in store.list_documents() if d["name"] == "facture.pdf")
    assert doc["n_pages"] == 3


def test_embedding_errors_are_retried_on_next_sync(setup):
    _, store, embedder, ingestor, inbox = setup
    (inbox / "facture.pdf").write_bytes(make_pdf(INVOICE))

    def broken(texts):
        raise ConnectionError("API unreachable")

    ingestor.embedder = NS(tokenizer=embedder.tokenizer, embed_passages=broken)
    assert ingestor.sync().failed == ["facture.pdf"]
    assert store.list_documents() == []  # not recorded, so it is retried

    ingestor.embedder = embedder
    assert ingestor.sync().added == ["facture.pdf"]


def test_retrieval_finds_the_right_passage_and_respects_the_document_filter(setup):
    settings, store, embedder, ingestor, inbox = setup
    (inbox / "facture.pdf").write_bytes(make_pdf(INVOICE))
    (inbox / "contrat.pdf").write_bytes(make_pdf(CONTRACT))
    ingestor.sync()
    engine = RagEngine(settings, store, embedder, client=object())

    hits = engine.retrieve("Combien faut-il payer ?", k=3)
    assert hits[0].document_name == "facture.pdf"
    assert "4 820" in hits[0].content

    hits = engine.retrieve("Quelle est la durée du contrat ?", k=3)
    assert hits[0].document_name == "contrat.pdf"

    contract_id = next(d["id"] for d in store.list_documents() if d["name"] == "contrat.pdf")
    hits = engine.retrieve("Combien faut-il payer ?", document_ids=[contract_id], k=3)
    assert hits and {h.document_name for h in hits} == {"contrat.pdf"}


def test_answer_goes_through_the_openai_client(setup):
    settings, store, embedder, ingestor, inbox = setup
    (inbox / "facture.pdf").write_bytes(make_pdf(INVOICE))
    ingestor.sync()

    calls = []

    def create(**params):
        calls.append(params)
        return NS(
            choices=[NS(message=NS(content="4 820 euros TTC [1]."), finish_reason="stop")],
            model="fake", usage=NS(prompt_tokens=1, completion_tokens=1),
        )

    client = NS(chat=NS(completions=NS(create=create)))
    engine = RagEngine(settings, store, embedder, client=client)
    answer = engine.answer("Quel est le montant total ?")

    assert calls[0]["model"] == settings.openai_model
    assert "4 820" in calls[0]["messages"][1]["content"]
    assert answer.text == "4 820 euros TTC [1]."
    assert answer.sources[0].document_name == "facture.pdf"


# --- private spaces ----------------------------------------------------------------

SPACE_A = "space-a-0123456789abcdef"
SPACE_B = "space-b-0123456789abcdef"


def test_uploads_are_only_visible_from_their_own_space(setup):
    settings, store, embedder, ingestor, inbox = setup
    (inbox / "contrat.pdf").write_bytes(make_pdf(CONTRACT))  # shared Drive document
    ingestor.sync()
    invoice = ingest_upload(settings, store, embedder, "facture.pdf", make_pdf(INVOICE), SPACE_A)
    engine = RagEngine(settings, store, embedder, client=object())

    def names(space):
        return {d["name"]: d["mine"] for d in store.list_documents(space)}

    assert names(SPACE_A) == {"facture.pdf": True, "contrat.pdf": False}
    assert names(SPACE_B) == {"contrat.pdf": False}
    assert names(None) == {"contrat.pdf": False}

    hits = engine.retrieve("Combien faut-il payer ?", k=3, workspace=SPACE_A)
    assert hits[0].document_name == "facture.pdf"
    # Space B never reaches the invoice, even when it asks for its ID explicitly.
    for document_ids in (None, [invoice["id"]]):
        hits = engine.retrieve("Combien faut-il payer ?", document_ids, k=3, workspace=SPACE_B)
        assert "facture.pdf" not in {h.document_name for h in hits}

    settings.share_drive_documents = False
    assert engine.retrieve("Quelle est la durée du contrat ?", workspace=SPACE_B) == []

    assert not store.delete_workspace_document(invoice["id"], SPACE_B)
    assert store.delete_workspace_document(invoice["id"], SPACE_A)
    assert names(SPACE_A) == {"contrat.pdf": False}


def test_drive_sync_never_touches_uploads(setup):
    settings, store, embedder, ingestor, inbox = setup
    ingest_upload(settings, store, embedder, "facture.pdf", make_pdf(INVOICE), SPACE_A)

    report = ingestor.sync()  # empty Drive folder
    assert report.deleted == [] and report.added == []
    assert [d["name"] for d in store.list_documents(SPACE_A)] == ["facture.pdf"]


def test_same_file_uploaded_twice_replaces_itself(setup):
    settings, store, embedder, _, _ = setup
    for _ in range(2):
        ingest_upload(settings, store, embedder, "facture.pdf", make_pdf(INVOICE), SPACE_A)
    assert store.count_workspace_documents(SPACE_A) == 1


def test_expired_uploads_are_deleted_but_drive_documents_stay(setup):
    settings, store, embedder, ingestor, inbox = setup
    (inbox / "contrat.pdf").write_bytes(make_pdf(CONTRACT))
    ingestor.sync()
    old = ingest_upload(settings, store, embedder, "old.pdf", make_pdf(INVOICE), SPACE_A)
    ingest_upload(settings, store, embedder, "new.pdf", make_pdf(CONTRACT), SPACE_A)
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(
            "UPDATE documents SET ingested_at = now() - interval '25 hours' WHERE workspace IS NOT NULL OR id = %s",
            (old["id"],),
        )
        conn.execute("UPDATE documents SET ingested_at = now() WHERE name = 'new.pdf'")

    assert store.delete_expired_uploads(max_age_hours=24) == 1
    assert {d["name"] for d in store.list_documents(SPACE_A)} == {"new.pdf", "contrat.pdf"}


def test_api_upload_ask_and_delete(setup, monkeypatch):
    from fastapi.testclient import TestClient

    from rag_drive import api

    settings, store, embedder, _, _ = setup
    settings.max_upload_mb = 1
    settings.max_documents_per_space = 1
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "questions", api.RateLimiter("Question"))
    monkeypatch.setattr(api, "uploads", api.RateLimiter("Upload"))
    monkeypatch.setattr(api.state, "store", store, raising=False)
    monkeypatch.setattr(api.state, "embedder", embedder)
    monkeypatch.setattr(
        api.state, "engine", RagEngine(settings, store, embedder, client=object()), raising=False
    )
    client = TestClient(api.app)  # no `with`: skips the lifespan (real database, real keys)

    def upload(space, data, name="facture.pdf"):
        return client.post(
            "/upload", data={"workspace": space}, files={"file": (name, data, "application/pdf")}
        )

    response = upload(SPACE_A, make_pdf(INVOICE))
    assert response.status_code == 200, response.text
    doc_id = response.json()["id"]

    assert upload("short", make_pdf(INVOICE)).status_code == 422  # malformed space key
    assert upload(SPACE_A, make_pdf(CONTRACT)).status_code == 409  # space is full
    assert upload(SPACE_B, b"%PDF" + b"0" * 1024 * 1024).status_code == 413
    assert upload(SPACE_B, b"hello").status_code == 422

    assert [d["id"] for d in client.get("/documents", params={"workspace": SPACE_A}).json()] == [doc_id]
    assert client.get("/documents", params={"workspace": SPACE_B}).json() == []

    question = {"question": "Combien faut-il payer ?", "document_ids": [doc_id]}
    assert client.post("/retrieve", json={**question, "workspace": SPACE_B}).json() == []
    hits = client.post("/retrieve", json={**question, "workspace": SPACE_A}).json()
    assert hits[0]["document_name"] == "facture.pdf"

    assert client.delete(f"/documents/{doc_id}", params={"workspace": SPACE_B}).status_code == 404
    assert client.delete(f"/documents/{doc_id}", params={"workspace": SPACE_A}).status_code == 200
    assert client.get("/documents", params={"workspace": SPACE_A}).json() == []
