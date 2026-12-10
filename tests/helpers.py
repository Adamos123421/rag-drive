import re
import zlib

import numpy as np
from fpdf import FPDF


def make_pdf(pages: list[str]) -> bytes:
    """Build a small text PDF, one string per page ("" makes a blank page)."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


class WhitespaceTokenizer:
    """Stands in for a real tokenizer: one token per word, with character offsets."""

    def __call__(self, text, **_ignored):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


class HashEmbedder:
    """Offline stand-in for an embedding model: hashed bag of words, normalised.

    Texts sharing words get similar vectors, which is enough to test the pipeline
    without an API key or a model download.
    """

    dim = 256
    model_name = "hash"
    tokenizer = WhitespaceTokenizer()

    def check_chunk_size(self, chunk_tokens: int) -> None:
        pass

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[0] = 0.01  # never a zero vector (cosine distance would be NaN)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dim] += 1.0
        return vector / np.linalg.norm(vector)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)
