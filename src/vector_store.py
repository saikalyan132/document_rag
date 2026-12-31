import sys
import faiss
from src.embeddings import embed_texts


def build_index(chunks):
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search(index, chunks, question, top_k=3):
    question_vector = embed_texts([question])
    scores, positions = index.search(question_vector, min(top_k, len(chunks)))

    return [
        {**chunks[position], "score": float(score)}
        for score, position in zip(scores[0], positions[0])
    ]


if __name__ == "__main__":
    from src.document_loader import load_pdf
    from src.text_splitter import split_pages

    chunks = split_pages(load_pdf(sys.argv[1]))
    index = build_index(chunks)

    for result in search(index, chunks, sys.argv[2], top_k=5):
        print(f"\n{result['source']} | page {result['page']} | score {result['score']:.2f}")
        print(result["text"][:250])
        