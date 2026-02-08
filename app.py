import streamlit as st
import numpy as np
import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="PDF Insight Engine",
    layout="wide",
)

st.markdown("""
<style>
body { background-color: #0e1117; }
.main { padding: 2rem; }
h1 { font-weight: 700; }
.insight-box {
    background: #111827;
    border-left: 5px solid #22c55e;
    padding: 1.2rem;
    border-radius: 10px;
    margin-top: 1rem;
}
.source-box {
    background: #020617;
    border: 1px solid #1f2937;
    padding: 0.6rem;
    border-radius: 8px;
    margin-top: 0.4rem;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

def ask_llama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )
    response.raise_for_status()
    return response.json()["response"]

def load_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append((i + 1, text))

    return pages

def build_vector_store(pages):
    texts = [text for _, text in pages]
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9)
    vectors = vectorizer.fit_transform(texts)
    return vectorizer, vectors


def retrieve_context(question, vectorizer, vectors, pages, top_k=3):
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, vectors)[0]
    top_indices = scores.argsort()[-top_k:][::-1]

    context = ""
    source_pages = []

    for i in top_indices:
        page_num, text = pages[i]
        context += f"\n{text}\n"
        source_pages.append(page_num)

    return context, source_pages


with st.sidebar:
    st.markdown("## 📄 PDF Insight Engine")
    st.caption("Ask grounded questions from your document")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("""
    1. Upload a PDF  
    2. Ask a question  
    3. Get answers with source pages  
    """)

st.markdown("# Document Question Answering")

if uploaded_file:
    pages = load_pdf(uploaded_file)
    vectorizer, vectors = build_vector_store(pages)

    st.success(f"PDF loaded ({len(pages)} pages)")

    question = st.text_input(
        "Ask a question",
        placeholder="e.g. What are the levels of management?"
    )

    if question:
        context, source_pages = retrieve_context(
            question, vectorizer, vectors, pages
        )

        prompt = f"""
Answer ONLY using the context below.

Context:
{context}

Question:
{question}

Answer clearly and concisely.
"""

        answer = ask_llama(prompt)

        st.markdown("### ✅ Insight")
        st.markdown(
            f"<div class='insight-box'>{answer}</div>",
            unsafe_allow_html=True
        )

        st.markdown("### 📌 Source Pages")
        for p in sorted(set(source_pages)):
            st.markdown(
                f"<div class='source-box'>Page {p}</div>",
                unsafe_allow_html=True
            )
else:
    st.info("Upload a PDF to begin.")
