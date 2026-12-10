from helpers import make_pdf

from rag_drive.pdf import clean_text, extract_pages


def test_extracts_text_per_page_and_skips_blank_pages():
    data = make_pdf(["First page about invoices.", "", "Third page about contracts."])
    pages = extract_pages(data)

    assert [p.number for p in pages] == [1, 3]
    assert "invoices" in pages[0].text
    assert "contracts" in pages[1].text


def test_pdf_without_text_returns_nothing():
    assert extract_pages(make_pdf(["", ""])) == []


def test_clean_text():
    assert clean_text("a\x00b   c \n\n\n\n d e") == "ab c\n\nd e"
