import streamlit as st
import re
import fitz
import os
import time
import numpy as np
import os

from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import pipeline

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ---------------------------
# PAGE SETTINGS + UI
# ---------------------------

st.set_page_config(page_title="College AI Assistant", layout="wide")

st.markdown("""
<style>
.stChatMessage {
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 10px;
}
[data-testid="stChatMessage-user"] {
    background-color: #DCF8C6;
}
[data-testid="stChatMessage-assistant"] {
    background-color: #F1F0F0;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 College AI Assistant")
st.write("Ask questions from your Syllabus PDF")

# ---------------------------
# MODEL (FLAN-T5)
# ---------------------------

@st.cache_resource
def load_model():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-small"
    )

generator = load_model()

# ---------------------------
# SESSION
# ---------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_files" not in st.session_state:
    st.session_state.pdf_files = None

# ---------------------------
# SIDEBAR
# ---------------------------

st.sidebar.header("📂 Settings")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs", type="pdf", accept_multiple_files=True
)

st.session_state.pdf_files = uploaded_files

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_history = []

# ---------------------------
# LOAD MULTI PDF
# ---------------------------

def load_multiple_pdfs(files):
    docs = []
    for file in files:
        reader = PdfReader(file)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"page": i+1, "source": file.name}
                ))
    return docs

# ---------------------------
# VECTORSTORE
# ---------------------------

@st.cache_resource
def create_vectorstore(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150
    )
    splits = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(splits, embeddings)

# ---------------------------
# BUILD VECTORSTORE
# ---------------------------

if st.session_state.pdf_files and st.session_state.vectorstore is None:
    with st.spinner("Processing PDFs..."):
        docs = load_multiple_pdfs(st.session_state.pdf_files)
        st.session_state.vectorstore = create_vectorstore(docs)
        st.success("PDFs Loaded!")

# ---------------------------
# ✅ FINAL SMART ANSWER (ONLY ONE)
# ---------------------------

def smart_answer(prompt, context):
    try:
        context = re.sub(r'\s+', ' ', context).strip()
        context = context[:800]

        full_prompt = f"""
You are a helpful college assistant.

Answer the question clearly using ONLY the context below.

Context:
{context}

Question:
{prompt}

Instructions:
- Give a clear and correct answer
- Do NOT repeat words
- Do NOT repeat headings
- Keep it simple and meaningful

Answer:
"""

        result = generator(
            full_prompt,
            max_new_tokens=150,
            temperature=0.2,
            do_sample=False
        )[0]["generated_text"]

        answer = result.replace(full_prompt, "").strip()

        lines = answer.split("\n")
        cleaned_lines = []
        for line in lines:
            if line.strip() and line.strip() not in cleaned_lines:
                cleaned_lines.append(line.strip())

        final_answer = "\n".join(cleaned_lines)

        return final_answer if final_answer else "Answer not found in document."

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# ---------------------------
# CONFIDENCE SCORE
# ---------------------------

def get_confidence(query, docs, embeddings):
    query_vec = embeddings.embed_query(query)
    doc_vecs = [embeddings.embed_query(d.page_content[:300]) for d in docs]
    sims = cosine_similarity([query_vec], doc_vecs)[0]
    return round(float(np.mean(sims)) * 100, 2)

# ---------------------------
# FIGURE EXTRACTION
# ---------------------------

def show_figure(pdf_files, fig_num):
    try:
        for file in pdf_files:
            file.seek(0)
            doc = fitz.open(stream=file.read(), filetype="pdf")

            for page in doc:
                text = page.get_text()

                if re.search(rf"(Figure|Fig\.?)\s*{fig_num}", text, re.IGNORECASE):
                    images = page.get_images()

                    for img in images:
                        xref = img[0]
                        try:
                            base_image = doc.extract_image(xref)
                            image_bytes = base_image["image"]

                            if len(image_bytes) < 2 * 1024 * 1024:
                                return image_bytes
                        except:
                            continue
        return None
    except:
        return None

# ---------------------------
# TYPEWRITER EFFECT
# ---------------------------

def typewriter(text):
    placeholder = st.empty()
    out = ""
    for ch in text:
        out += ch
        placeholder.markdown(out)
        time.sleep(0.003)

# ---------------------------
# CHAT
# ---------------------------

query = st.chat_input("Ask a question...")

if query:

    st.session_state.chat_history.append({"role": "You", "type": "text", "content": query})

    if st.session_state.vectorstore is None:
        st.session_state.chat_history.append({
            "role": "AI",
            "type": "text",
            "content": "Upload PDF first."
        })
    else:

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        results = retriever.invoke(query)

        pages = sorted(set([d.metadata.get("page") for d in results]))
        sources = set([d.metadata.get("source") for d in results])

        context = " ".join([d.page_content for d in results])

        answer = smart_answer(query, context)

        confidence = get_confidence(
            query, results,
            st.session_state.vectorstore.embedding_function
        )

        answer += f"\n\n🔎 Confidence: {confidence}%"
        answer += f"\n📄 Pages: {pages}"
        answer += f"\n📚 Files: {', '.join(sources)}"

        st.session_state.chat_history.append({
            "role": "AI",
            "type": "text",
            "content": answer
        })

# ---------------------------
# DISPLAY CHAT
# ---------------------------

st.markdown("### 💬 Chat")

for msg in st.session_state.chat_history:
    role = "user" if msg["role"] == "You" else "assistant"

    with st.chat_message(role):
        if msg["type"] == "text":
            typewriter(msg["content"])