from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader


@dataclass
class ParsedPage:
    page_number: int
    text: str


def parse_text(content: bytes, content_type: str) -> list[ParsedPage]:
    if content_type == "application/pdf":
        return _parse_pdf(content)
    return [ParsedPage(page_number=1, text=content.decode("utf-8"))]


def _parse_pdf(content: bytes) -> list[ParsedPage]:
    reader = PdfReader(BytesIO(content))
    return [
        ParsedPage(page_number=i + 1, text=page.extract_text() or "")
        for i, page in enumerate(reader.pages)
    ]
