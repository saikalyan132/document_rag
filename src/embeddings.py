from functools import lru_cache
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts):
    return get_model().encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")


if __name__ == "__main__":
    texts = [
        "Built dashboards using React",
        "Created user interfaces with a JavaScript library",
        "I cooked rice for dinner",
    ]
    vectors = embed_texts(texts)
    print("Shape:", vectors.shape)
    print("Related:", round(float(vectors[0] @ vectors[1]), 2))
    print("Unrelated:", round(float(vectors[0] @ vectors[2]), 2))
    