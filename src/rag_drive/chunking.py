"""Token-based chunking.

The text is tokenised with the embedding model's own tokenizer, so every chunk is
guaranteed to fit the model's input window and nothing is silently truncated at
embedding time. Chunks are sliding windows of tokens with an overlap, may cross page
boundaries, and remember which pages they come from (for citations).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from .pdf import Page


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int
    n_tokens: int


# (page position in the list, start char, end char) of one token
_Token = tuple[int, int, int]


def _tokenize(pages: list[Page], tokenizer) -> list[_Token]:
    stream: list[_Token] = []
    for position, page in enumerate(pages):
        encoding = tokenizer(
            page.text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,  # long pages exceed the model length; that's why we chunk
        )
        for start, end in encoding["offset_mapping"]:
            if end > start:
                stream.append((position, start, end))
    return stream


def _window_text(window: list[_Token], pages: list[Page]) -> str:
    # Slice the original text (not decoded tokens) so the chunk reads exactly like the PDF.
    parts = []
    for position, tokens in groupby(window, key=lambda t: t[0]):
        tokens = list(tokens)
        parts.append(pages[position].text[tokens[0][1] : tokens[-1][2]])
    return "\n".join(parts).strip()


def chunk_pages(pages: list[Page], tokenizer, max_tokens: int, overlap: int) -> list[Chunk]:
    if max_tokens <= 0 or not 0 <= overlap < max_tokens:
        raise ValueError("Need max_tokens > 0 and 0 <= overlap < max_tokens")
    stream = _tokenize(pages, tokenizer)
    chunks: list[Chunk] = []
    step = max_tokens - overlap
    start = 0
    while start < len(stream):
        window = stream[start : start + max_tokens]
        chunks.append(
            Chunk(
                index=len(chunks),
                text=_window_text(window, pages),
                page_start=pages[window[0][0]].number,
                page_end=pages[window[-1][0]].number,
                n_tokens=len(window),
            )
        )
        if start + max_tokens >= len(stream):
            break
        start += step
    return chunks
