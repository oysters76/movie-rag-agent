from io import BytesIO

from pypdf import PdfReader


def parse_text(content: bytes, content_type: str) -> str:
    if content_type == "application/pdf":
        return _parse_pdf(content)
    return content.decode("utf-8")


def _parse_pdf(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
