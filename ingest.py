import os
import pickle
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = "data"
INDEX_DIR = "index"

VECTOR_PATH = os.path.join(INDEX_DIR, "vectors.pkl")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.pkl")


def read_pdfs():
    texts = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(DATA_DIR, file))
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    texts.append(text)
    return "\n".join(texts)


def chunk_text(text, chunk_size=400):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]


def main():
    print("📄 Reading PDFs...")
    text = read_pdfs()

    print("✂️ Chunking text...")
    chunks = chunk_text(text)

    print("🧠 Creating TF-IDF vectors...")
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(chunks)

    os.makedirs(INDEX_DIR, exist_ok=True)

    with open(VECTOR_PATH, "wb") as f:
        pickle.dump((vectorizer, vectors), f)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("✅ Ingestion complete")
    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":
    main()


