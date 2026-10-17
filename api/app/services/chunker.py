from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {
            "chunk_index": i,
            "content": chunk,
            "token_count": len(chunk) // 4,
        }
        for i, chunk in enumerate(chunks)
    ]
