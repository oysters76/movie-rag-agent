import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.parser import ParsedPage

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)

_HEADER_PATTERN = re.compile(
    r"^(?:"
    r"#{1,6}\s+.+"          # Markdown headers: # Title, ## Section
    r"|[A-Z][A-Z\s]{4,80}$" # ALL CAPS lines (5-80 chars)
    r")",
    re.MULTILINE,
)


def _extract_nearest_header(text: str) -> str | None:
    matches = list(_HEADER_PATTERN.finditer(text))
    if not matches:
        return None
    header = matches[0].group().strip().lstrip("#").strip()
    return header[:200] if header else None


def chunk_text(pages: list[ParsedPage]) -> list[dict]:
    results = []
    global_index = 0

    for page in pages:
        if not page.text.strip():
            continue

        section_header = _extract_nearest_header(page.text)
        page_chunks = _splitter.split_text(page.text)

        for chunk_content in page_chunks:
            chunk_header = _extract_nearest_header(chunk_content)

            results.append({
                "chunk_index": global_index,
                "content": chunk_content,
                "token_count": len(chunk_content) // 4,
                "metadata": {
                    "page_number": page.page_number,
                    "section_header": chunk_header or section_header,
                },
            })
            global_index += 1

    return results
