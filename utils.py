import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
import requests



# ---------- PDF LOADER ----------
def load_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append({
                "page": i + 1,
                "text": text
            })

    return pages


# ---------- VECTOR STORE ----------
def build_vector_store(pages):
    texts = [p["text"] for p in pages]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.9,
        min_df=1
    )
    vectors = vectorizer.fit_transform(texts)

    return vectorizer, vectors, texts   # 🔥 EXACTLY 3 VALUES


# ---------- RETRIEVAL ----------
def retrieve_context(question, vectorizer, vectors, chunks, top_k=3):
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, vectors)[0]

    top_indices = scores.argsort()[-top_k:][::-1]

    MAX_CHARS = 2500  # 🔥 CRITICAL FIX
    context = ""

    for i in top_indices:
        if len(context) + len(chunks[i]) > MAX_CHARS:
            break
        context += chunks[i] + "\n"

    return context, top_indices


# ---------- OLLAMA ----------

def ask_llama(prompt: str) -> str:
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_ctx": 4096,
                    "temperature": 0.2
                }
            },
            timeout=180
        )
        response.raise_for_status()
        return response.json()["response"]

    except Exception as e:
        return "⚠️ LLM failed to respond. Try a shorter question."
