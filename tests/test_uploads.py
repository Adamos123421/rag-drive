"""Upload checks that don't need a database: rejections, file names, rate limits."""

import pytest
from fastapi import HTTPException
from helpers import HashEmbedder, make_pdf

from rag_drive.api import RateLimiter
from rag_drive.config import Settings
from rag_drive.ingest import UploadRejected, clean_filename, ingest_upload


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, chunk_tokens=64, chunk_overlap=16, **overrides)


@pytest.mark.parametrize(
    "data, message",
    [
        (b"MZ\x90\x00 not a pdf", "not a PDF"),
        (b"%PDF-1.7 garbage", "could not be read"),
        (make_pdf(["", ""]), "No text found"),
        (make_pdf(["one", "two", "three"]), "3 pages; the limit is 2"),
    ],
)
def test_bad_uploads_are_rejected_before_any_embedding(data, message):
    def no_embedding(texts):
        raise AssertionError("must not embed a rejected file")

    embedder = HashEmbedder()
    embedder.embed_passages = no_embedding
    with pytest.raises(UploadRejected, match=message):
        ingest_upload(settings(max_upload_pages=2), None, embedder, "x.pdf", data, "space")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("rapport.pdf", "rapport.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\Users\\me\\Contrat 2026 (v2).pdf", "Contrat 2026 (v2).pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
    ],
)
def test_file_names_are_cleaned(name, expected):
    assert clean_filename(name) == expected


def test_file_names_lose_markup():
    name = clean_filename('<img src=x onerror="alert(1)">.pdf')
    assert not set("<>\"'=") & set(name)


def test_rate_limiter_counts_each_space_and_the_whole_app():
    limiter = RateLimiter("Question")
    limiter.hit("a", per_space=2, total=3)
    limiter.hit("a", per_space=2, total=3)
    with pytest.raises(HTTPException, match="this space") as error:
        limiter.hit("a", per_space=2, total=3)
    assert error.value.status_code == 429

    limiter.hit("b", per_space=2, total=3)  # another space still has room...
    with pytest.raises(HTTPException, match="whole demo"):
        limiter.hit("c", per_space=2, total=3)  # ...until the app-wide cap is reached


def test_rate_limiter_forgets_old_events():
    limiter = RateLimiter("Question", window=0.0)
    for _ in range(5):
        limiter.hit("a", per_space=1, total=1)
