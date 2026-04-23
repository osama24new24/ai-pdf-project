import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np

st.set_page_config(page_title="AI PDF Assistant", layout="wide")
st.title("📄 AI PDF Assistant (Stable Version)")

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:

    reader = PdfReader(uploaded_file)

    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    st.success("PDF loaded successfully!")

    # Split text
    chunks = [c for c in text.split("\n") if len(c.strip()) > 20]

    # embeddings
    embeddings = model.encode(chunks)

    # =========================
    # SIMPLE SEARCH (NO FAISS)
    # =========================
    def ask(question):

        q_emb = model.encode([question])[0]

        scores = np.dot(embeddings, q_emb)

        best_idx = np.argmax(scores)

        return chunks[best_idx]

    # Summary
    if st.button("Generate Summary"):
        st.subheader("Summary")
        st.write(" ".join(text.split()[:120]))

    # Q&A
    st.subheader("Ask Questions")

    question = st.text_input("Type your question")

    if question:
        answer = ask(question)
        st.write(answer)