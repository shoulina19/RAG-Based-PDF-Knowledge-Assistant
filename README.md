RAG PDF Assistant (Offline, Ollama-powered)
Project Overview

RAG PDF Assistant is a Retrieval-Augmented Generation (RAG) based web application that allows users to upload a PDF, ask questions, and receive accurate answers grounded strictly in the document content, along with the source page reference.

This project runs fully offline using Ollama (LLaMA 3) and does not rely on paid APIs, making it privacy-preserving and cost-free.

Problem Statement

Large PDFs (academic notes, product documents, policies) are hard to search and understand quickly.
Traditional keyword search fails to capture meaning and context.

Goal:
1.Build a system that:
2.Understands user question
3.Retrieves the most relevant content from a PDF
4.Generates accurate answers only from the document
5.Shows where the answer came from

Solution Approach (RAG Pipeline):

PDF Upload
   ↓
Text Extraction (pypdf)
   ↓
Chunking (page-aware)
   ↓
TF-IDF Vectorization
   ↓
Cosine Similarity Search
   ↓
Context Selection (Top-K chunks)
   ↓
LLaMA-3 via Ollama
   ↓
Answer + Source Page

Key Features:
1.Upload any PDF file
2.Ask natural language questions
3.Context-aware answers using RAG
4.Source page tracking (answer traceability)
5.Fully offline & privacy-friendly
6.Clean web UI using Streamlit

 Tech Stack:
Layer           	Technology
UI	                Streamlit
LLM	LLaMA-3       (via Ollama)
NLP	TF-IDF,      Cosine Similarity
PDF Processing	      pypdf
Backend	             Python
Deployment	       Localhost


Project Structure:
RAG-Knowledge-Assistant/
│
├── app.py              # Streamlit web app
├── ingest.py           # PDF reading & chunking
├── utils.py            # TF-IDF + LLM helper functions
├── requirements.txt
│
├── data/
│   └── uploaded.pdf
│
└── index/
    ├── chunks.npy
    └── tfidf.pkl

How to Run Locally:

1️.Start Ollama
ollama run llama3

2️.Install dependencies
pip install -r requirements.txt

3️.Run the app
python -m streamlit run app.py


Open browser → http://localhost:8501