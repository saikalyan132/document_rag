import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_pages(pages, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = []

    for page in pages:
        for piece in splitter.split_text(page["text"]):
            chunks.append(
                {"text": piece, "source": page["source"], "page": page["page"]}
            )

    return chunks


if __name__ == "__main__":
    from src.document_loader import load_pdf

    chunks = split_pages(load_pdf(sys.argv[1]))
    print("Total chunks:", len(chunks))
    for number, chunk in enumerate(chunks[:3], start=1):
        print(f"\nChunk {number} | {chunk['source']} | page {chunk['page']}")
        print(chunk["text"][:200])