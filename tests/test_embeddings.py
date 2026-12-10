from types import SimpleNamespace as NS

import numpy as np
import pytest
import tiktoken

from rag_drive.chunking import chunk_pages
from rag_drive.embeddings import OpenAIEmbedder, TiktokenTokenizer
from rag_drive.pdf import Page


def test_tiktoken_offsets_slice_back_to_the_original_text():
    tokenizer = TiktokenTokenizer(tiktoken.get_encoding("cl100k_base"))
    text = "Le délai de paiement est de 30 jours — 4 820 € TTC."
    spans = tokenizer(text)["offset_mapping"]

    assert "".join(text[s:e] for s, e in spans) == text


def test_chunking_with_tiktoken_counts_real_tokens():
    tokenizer = TiktokenTokenizer(tiktoken.get_encoding("cl100k_base"))
    pages = [Page(1, "Facture numéro 117. " * 40)]
    chunks = chunk_pages(pages, tokenizer, max_tokens=50, overlap=10)

    assert len(chunks) > 1
    assert all(c.n_tokens <= 50 for c in chunks)
    assert chunks[0].text.startswith("Facture numéro 117.")


class FakeOpenAI:
    """Records calls; returns embeddings out of order, like the API is allowed to."""

    def __init__(self, dim):
        self.dim = dim
        self.calls = []
        self.embeddings = NS(create=self.create)

    def create(self, model, input, **kwargs):
        self.calls.append((model, list(input), kwargs))
        data = [NS(index=i, embedding=[float(i + 1)] * self.dim) for i in range(len(input))]
        return NS(data=list(reversed(data)))


def test_openai_embedder_batches_keeps_order_and_normalises():
    fake = FakeOpenAI(dim=1536)
    embedder = OpenAIEmbedder("text-embedding-3-small", client=fake)
    embedder.BATCH_SIZE = 2

    vectors = embedder.embed_passages(["a", "b", "c"])

    assert [len(call[1]) for call in fake.calls] == [2, 1]
    assert vectors.shape == (3, 1536)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.dim == 1536


def test_openai_embedder_passes_dimensions():
    fake = FakeOpenAI(dim=512)
    embedder = OpenAIEmbedder("text-embedding-3-large", dimensions=512, client=fake)

    assert embedder.embed_query("q").shape == (512,)
    assert fake.calls[0][2] == {"dimensions": 512}


def test_too_many_dimensions_for_the_index_is_refused():
    with pytest.raises(ValueError, match="OPENAI_EMBEDDING_DIMENSIONS"):
        OpenAIEmbedder("text-embedding-3-large")
