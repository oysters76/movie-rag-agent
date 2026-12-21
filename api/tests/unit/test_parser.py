"""Layer 1 — unit tests for the document parser.

Tests parse_text() which routes PDF content through pypdf and everything
else through UTF-8 decoding.  No DB, no network, no mocking required.
"""

from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.services.parser import ParsedPage, parse_text

pytestmark = pytest.mark.unit


def _make_pdf(*page_texts: str) -> bytes:
    """Build a minimal in-memory PDF with the given page texts.

    pypdf's PdfWriter can only add blank pages — it cannot inject text without
    reportlab.  So we use a raw PDF content stream for pages that need text,
    and PdfWriter for blank-page tests.
    """
    if not page_texts or all(t == "" for t in page_texts):
        writer = PdfWriter()
        for _ in (page_texts or [""]):
            writer.add_blank_page(width=72, height=72)
        buf = BytesIO()
        writer.write(buf)
        return buf.getvalue()

    parts = []
    obj_count = 0
    page_obj_ids = []

    for text in page_texts:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        stream_bytes = stream.encode("latin-1")

        content_id = obj_count + 1
        page_id = obj_count + 2
        obj_count += 2

        parts.append(
            (content_id, f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\n"
             f"stream\n{stream}\nendstream\nendobj\n")
        )
        parts.append(
            (page_id, f"{page_id} 0 obj\n<< /Type /Page /Parent {obj_count + 1} 0 R "
             f"/MediaBox [0 0 612 792] "
             f"/Contents {content_id} 0 R "
             f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 "
             f"/BaseFont /Helvetica >> >> >> >>\nendobj\n")
        )
        page_obj_ids.append(page_id)

    pages_id = obj_count + 1
    catalog_id = obj_count + 2

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    parts.append(
        (pages_id, f"{pages_id} 0 obj\n<< /Type /Pages /Kids [{kids}] "
         f"/Count {len(page_obj_ids)} >>\nendobj\n")
    )
    parts.append(
        (catalog_id, f"{catalog_id} 0 obj\n<< /Type /Catalog "
         f"/Pages {pages_id} 0 R >>\nendobj\n")
    )

    body = "%PDF-1.4\n"
    offsets = {}
    for oid, text in parts:
        offsets[oid] = len(body)
        body += text

    xref_offset = len(body)
    total_objs = catalog_id + 1
    xref = f"xref\n0 {total_objs}\n"
    xref += "0000000000 65535 f \n"
    for i in range(1, total_objs):
        xref += f"{offsets[i]:010d} 00000 n \n"
    xref += f"trailer\n<< /Size {total_objs} /Root {catalog_id} 0 R >>\n"
    xref += f"startxref\n{xref_offset}\n%%EOF\n"

    return (body + xref).encode("latin-1")


class TestParseText:
    def test_plain_text_decoding(self):
        assert parse_text(b"hello world", "text/plain") == [
            ParsedPage(page_number=1, text="hello world")
        ]

    def test_utf8_with_special_chars(self):
        text = "café résumé naïve"
        assert parse_text(text.encode("utf-8"), "text/plain") == [
            ParsedPage(page_number=1, text=text)
        ]

    def test_pdf_single_page(self):
        pdf_bytes = _make_pdf("Hello from PDF")
        result = parse_text(pdf_bytes, "application/pdf")
        assert len(result) == 1
        assert result[0].page_number == 1
        assert "Hello from PDF" in result[0].text

    def test_pdf_multi_page(self):
        pdf_bytes = _make_pdf("Page one content", "Page two content")
        result = parse_text(pdf_bytes, "application/pdf")
        assert [page.page_number for page in result] == [1, 2]
        assert "Page one content" in result[0].text
        assert "Page two content" in result[1].text

    def test_pdf_blank_page(self):
        pdf_bytes = _make_pdf("")
        result = parse_text(pdf_bytes, "application/pdf")
        assert len(result) == 1
        assert result[0].text.strip() == ""

    def test_unknown_content_type_decodes_as_utf8(self):
        assert parse_text(b"# Heading", "text/markdown") == [
            ParsedPage(page_number=1, text="# Heading")
        ]
