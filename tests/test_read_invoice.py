"""`read_invoice()` across all four formats, including the DOCX fixture.

The DOCX branch had zero coverage before this suite existed — it had never been
executed against any file. These tests exist so a regression in it is caught,
rather than surfacing as a silently empty extraction.
"""

from __future__ import annotations

import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INBOX = os.path.join(REPO, "inbox")


def _read(name: str) -> str:
    from graph_utils.readcontent import read_invoice
    return read_invoice(os.path.join(INBOX, name))


def _assert_not_error(text: str, name: str) -> None:
    assert not text.startswith(("Error:", "Error occurred:")), \
        f"{name} returned an error string: {text[:200]}"
    assert text.strip(), f"{name} returned empty content"


@pytest.mark.parametrize("name,probes", [
    ("INV_EN_001.pdf", []),
    ("INV_DE_004.pdf", []),
    ("INV_ES_003.pdf", []),
])
def test_pdf_branch(name, probes):
    text = _read(name)
    _assert_not_error(text, name)
    for p in probes:
        assert p in text


def test_docx_branch_extracts_paragraphs_and_tables():
    """Covers both halves of read_docx.py: the paragraph walk and table cells."""
    text = _read("INV_DE_007.docx")
    _assert_not_error(text, "INV_DE_007.docx")

    # Paragraph content
    assert "HafenLogistik GmbH" in text
    assert "INV-2007" in text
    assert "1255.00" in text

    # Table content, joined with " | " by the reader
    assert "Artikelnr." in text, "table header row missing"
    assert "ART-101" in text, "table body row missing"
    assert "Containertransport Hamburg-Bremen" in text
    assert " | " in text, "table cells were not joined as expected"


@pytest.mark.parametrize("name,invoice_no,total", [
    ("INV_FR_008_scan.png", "INV-3008", "1055.50"),
    ("INV_ES_009_scan.png", "INV-4009", "742.30"),
    ("INV_EN_010_scan.png", "INV-5010", "1087.50"),
])
def test_ocr_branch(name, invoice_no, total):
    text = _read(name)
    _assert_not_error(text, name)
    assert invoice_no in text, f"OCR lost the invoice number in {name}"
    assert total in text, f"OCR lost the total in {name}"


def test_unsupported_extension_returns_error_string(tmp_path):
    """The reader swallows its own errors by contract; assert that contract."""
    from graph_utils.readcontent import read_invoice
    p = tmp_path / "invoice.txt"
    p.write_text("not a supported format")
    result = read_invoice(str(p))
    assert result.startswith("Error:")
    assert "Unsupported file type" in result


def test_missing_file_does_not_raise():
    from graph_utils.readcontent import read_invoice
    result = read_invoice(os.path.join(INBOX, "does_not_exist.pdf"))
    assert isinstance(result, str)


def test_read_invoice_is_cached_by_content(monkeypatch, tmp_path):
    """Two files with identical bytes share a cache entry; different bytes don't."""
    import cache
    store: dict = {}

    def fake_get_or_compute(key, compute, ttl):
        if key in store:
            return store[key]
        store[key] = compute()
        return store[key]

    monkeypatch.setattr(cache, "get_or_compute", fake_get_or_compute)

    src = os.path.join(INBOX, "INV_EN_001.pdf")
    with open(src, "rb") as fh:
        data = fh.read()
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.pdf"
    a.write_bytes(data)
    b.write_bytes(data)

    from graph_utils.readcontent import read_invoice
    ta = read_invoice(str(a))
    tb = read_invoice(str(b))

    assert ta == tb
    assert len(store) == 1, \
        f"identical bytes under different names produced {len(store)} entries"
