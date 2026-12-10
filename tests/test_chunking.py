import pytest
from helpers import WhitespaceTokenizer

from rag_drive.chunking import chunk_pages
from rag_drive.pdf import Page


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_windows_have_requested_size_and_overlap():
    pages = [Page(1, words(25))]
    chunks = chunk_pages(pages, WhitespaceTokenizer(), max_tokens=10, overlap=3)

    assert [c.n_tokens for c in chunks] == [10, 10, 10, 4]
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert chunks[-1].text.split()[-1] == "w24"
    assert [c.index for c in chunks] == [0, 1, 2, 3]


def test_short_document_is_one_chunk():
    chunks = chunk_pages([Page(1, "hello world")], WhitespaceTokenizer(), max_tokens=50, overlap=5)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"


def test_chunks_track_pages_and_keep_original_text():
    pages = [Page(3, words(6, "a")), Page(4, "line one\nline two")]
    chunks = chunk_pages(pages, WhitespaceTokenizer(), max_tokens=8, overlap=0)

    assert (chunks[0].page_start, chunks[0].page_end) == (3, 4)
    # Text is sliced from the page, so newlines inside a page survive.
    assert chunks[0].text == "a0 a1 a2 a3 a4 a5\nline one"
    assert (chunks[1].page_start, chunks[1].page_end) == (4, 4)
    assert chunks[1].text == "line two"


def test_empty_input_gives_no_chunks():
    assert chunk_pages([], WhitespaceTokenizer(), max_tokens=10, overlap=2) == []


@pytest.mark.parametrize("max_tokens, overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_sizes_are_rejected(max_tokens, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "x")], WhitespaceTokenizer(), max_tokens=max_tokens, overlap=overlap)
