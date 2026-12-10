"""Text extraction from PDF bytes, page by page."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as shown in a PDF viewer
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")  # Postgres text columns reject NUL bytes
    text = text.encode("utf-8", "replace").decode("utf-8")  # drop broken surrogates
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class PageLimitExceeded(Exception):
    def __init__(self, pages: int, limit: int):
        super().__init__(f"{pages} pages, limit is {limit}")
        self.pages = pages
        self.limit = limit


def extract_pages(data: bytes, max_pages: int | None = None) -> list[Page]:
    """Return the non-empty pages of a PDF. Scanned PDFs (images only) return []."""
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")  # many "protected" PDFs open with an empty password
    if max_pages is not None and len(reader.pages) > max_pages:
        raise PageLimitExceeded(len(reader.pages), max_pages)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(Page(number=number, text=text))
    return pages
