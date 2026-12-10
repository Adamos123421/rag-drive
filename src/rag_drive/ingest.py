"""The pipeline: Drive folder -> download -> extract -> tokenise/chunk -> embed -> pgvector.

`Ingestor.sync()` compares the folder with the database and:
  - ingests new PDFs,
  - re-ingests PDFs whose content changed (Drive md5Checksum),
  - deletes PDFs removed from the folder (or trashed).

Run once:  python -m rag_drive.ingest
The API also runs it in the background every SYNC_INTERVAL_SECONDS.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .chunking import chunk_pages
from .config import Settings, get_settings
from .embeddings import get_embedder
from .pdf import PageLimitExceeded, extract_pages
from .sources import PdfSource, RemoteFile, make_source
from .store import Store

log = logging.getLogger(__name__)


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    unchanged: int = 0
    seconds: float = 0.0

    def __str__(self) -> str:
        return (
            f"added={len(self.added)} updated={len(self.updated)} deleted={len(self.deleted)} "
            f"failed={len(self.failed)} unchanged={self.unchanged} ({self.seconds:.1f}s)"
        )


class Ingestor:
    def __init__(self, settings: Settings, store: Store, embedder, source: PdfSource):
        embedder.check_chunk_size(settings.chunk_tokens)
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.source = source
        self._lock = threading.Lock()  # one sync at a time (background loop vs. POST /sync)

    def sync(self) -> SyncReport:
        with self._lock:
            started = time.perf_counter()
            report = SyncReport()
            remote = {f.file_id: f for f in self.source.list_pdfs()}
            known = self.store.document_checksums()

            gone = sorted(known.keys() - remote.keys())
            self.store.delete_documents(gone)
            report.deleted = gone

            for file in remote.values():
                previous = known.get(file.file_id)
                if previous == file.checksum:
                    report.unchanged += 1
                    continue
                ok = self.ingest_file(file)
                if not ok:
                    report.failed.append(file.name)
                elif previous is None:
                    report.added.append(file.name)
                else:
                    report.updated.append(file.name)

            report.seconds = time.perf_counter() - started
            if report.added or report.updated or report.deleted or report.failed:
                log.info("Sync: %s", report)
            return report

    def ingest_file(self, file: RemoteFile) -> bool:
        """Ingest one PDF. Returns False if it failed."""
        try:
            data = self.source.download(file.file_id)
        except Exception:
            # Network or permission problem: don't record it, the next sync retries.
            log.exception("Download failed for %s", file.name)
            return False

        started = time.perf_counter()
        try:
            pages = extract_pages(data)
            chunks = chunk_pages(
                pages,
                self.embedder.tokenizer,
                max_tokens=self.settings.chunk_tokens,
                overlap=self.settings.chunk_overlap,
            )
        except Exception as exc:
            # Broken or unsupported PDF: record it so we don't retry until the file changes.
            log.exception("Could not read %s", file.name)
            self.store.replace_document(file, status="failed", error=f"{type(exc).__name__}: {exc}")
            return False

        if not pages:
            self.store.replace_document(
                file, status="empty", error="No text layer found (scanned PDF?). OCR is not enabled."
            )
            log.warning("%s has no extractable text", file.name)
            return True

        try:
            embeddings = self.embedder.embed_passages([c.text for c in chunks])
        except Exception:
            # API key, quota or network problem: don't record it, the next sync retries.
            log.exception("Embedding failed for %s", file.name)
            return False

        self.store.replace_document(
            file, status="ready", n_pages=len(pages), chunks=chunks, embeddings=embeddings
        )
        log.info(
            "Ingested %s: %d pages, %d chunks, %d tokens in %.1fs",
            file.name, len(pages), len(chunks), sum(c.n_tokens for c in chunks),
            time.perf_counter() - started,
        )
        return True


class UploadRejected(Exception):
    """An uploaded file that can't be indexed. The message is safe to show to the visitor."""


def clean_filename(name: str | None) -> str:
    """Keep a display name safe: no path, no markup, bounded length."""
    name = re.split(r"[\\/]", name or "")[-1]
    name = re.sub(r"[^\w .()\-]", "_", name).strip(" .")[:120]
    return name or "document.pdf"


def ingest_upload(
    settings: Settings, store: Store, embedder, name: str, data: bytes, workspace: str
) -> dict:
    """Index a PDF uploaded by a visitor into their private space.

    Embedding API errors propagate unchanged (the API turns them into HTTP errors).
    """
    if not data.startswith(b"%PDF"):
        raise UploadRejected("This file is not a PDF.")
    try:
        pages = extract_pages(data, max_pages=settings.max_upload_pages)
    except PageLimitExceeded as exc:
        raise UploadRejected(
            f"This PDF has {exc.pages} pages; the limit is {exc.limit}."
        ) from None
    except Exception as exc:
        log.warning("Unreadable upload: %s", exc)
        raise UploadRejected("This PDF could not be read (damaged or password-protected?).") from None
    if not pages:
        raise UploadRejected("No text found in this PDF (scanned document?). OCR is not supported yet.")

    chunks = chunk_pages(
        pages, embedder.tokenizer, max_tokens=settings.chunk_tokens, overlap=settings.chunk_overlap
    )
    embeddings = embedder.embed_passages([c.text for c in chunks])
    digest = hashlib.md5(data).hexdigest()
    file = RemoteFile(
        file_id=f"upload:{workspace}:{digest}",  # same file uploaded twice replaces itself
        name=clean_filename(name),
        checksum=digest,
        modified_time=datetime.now(timezone.utc).isoformat(),
    )
    document_id = store.replace_document(
        file, status="ready", n_pages=len(pages), chunks=chunks, embeddings=embeddings,
        workspace=workspace,
    )
    log.info("Upload indexed: %d pages, %d chunks", len(pages), len(chunks))
    return {"id": document_id, "name": file.name, "n_pages": len(pages), "n_chunks": len(chunks)}


def build_ingestor(settings: Settings | None = None, store: Store | None = None) -> Ingestor:
    settings = settings or get_settings()
    embedder = get_embedder(settings)
    store = store or Store(settings.database_url, embedder.dim, settings.fts_language)
    return Ingestor(settings, store, embedder, make_source(settings))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ingestor = build_ingestor()
    print(ingestor.sync())


if __name__ == "__main__":
    main()
