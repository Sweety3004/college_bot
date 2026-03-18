import streamlit as st
import re
import fitz
import os
from pypdf import PdfReader
from difflib import SequenceMatcher

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ✅ NEW (replace Ollama)
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np


# ---------------------------
# PAGE SETTINGS + UI 🎨
# ---------------------------

st.set_page_config(page_title="College AI Assistant", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #eef2f3, #dfe9f3);
}
h1 {
    text-align: center;
    color: #2c3e50;
}
.stChatMessage {
    border-radius: 15px;
    padding: 10px;
    margin-bottom: 10px;
}
[data-testid="stChatMessage-user"] {
    background-color: #d1e7dd;
}
[data-testid="stChatMessage-assistant"] {
    background-color: #ffffff;
    border: 1px solid #ddd;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 College AI Assistant")
st.write("Ask questions from your Syllabus PDF")


# ---------------------------
# ✅ NEW MODEL (instead of Ollama)
# ---------------------------

from transformers import pipeline

@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="gpt2"
    )
    

generator = load_model()


# ---------------------------
# SESSION VARIABLES
# ---------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_file" not in st.session_state:
    st.session_state.pdf_file = None


# ---------------------------
# SIDEBAR
# ---------------------------

st.sidebar.header("📂 Settings")
st.sidebar.info(" Robotic.pdf")

uploaded_file = st.sidebar.file_uploader("Upload Custom PDF", type="pdf")

if uploaded_file:
    current_pdf_name = uploaded_file.name
    pdf_source = uploaded_file
else:
    current_pdf_name = "Robotic.pdf"
    pdf_path = r"C:\Users\sweet\college_bot\data\Robotic.pdf"
    pdf_source = pdf_path if os.path.exists(pdf_path) else None

if pdf_source is None and not uploaded_file:
    st.sidebar.error("Robotic.pdf not found.")

if "current_pdf_name" not in st.session_state or st.session_state.current_pdf_name != current_pdf_name:
    st.session_state.current_pdf_name = current_pdf_name
    st.session_state.vectorstore = None
    st.session_state.pdf_file = pdf_source

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_history = []


# ---------------------------
# LOAD PDF
# ---------------------------

def load_pdf(file):

    reader = PdfReader(file)

    docs = []
    start_collecting = False
    book_page_number = 0

    for i, page in enumerate(reader.pages):

        text = page.extract_text()

        if text:

            if not start_collecting:
                if re.search(r'chapter\s*1', text, re.IGNORECASE):
                    start_collecting = True
                    book_page_number = 1
                else:
                    continue
            else:
                book_page_number += 1

            docs.append(
                Document(
                    page_content=text,
                    metadata={"page": book_page_number}
                )
            )

    return docs


# ---------------------------
# VECTORSTORE
# ---------------------------

@st.cache_resource
def create_vectorstore(docs):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    splits = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(splits, embeddings)


# ---------------------------
# BUILD VECTORSTORE
# ---------------------------

if st.session_state.pdf_file and st.session_state.vectorstore is None:

    with st.spinner("Processing PDF..."):
        docs = load_pdf(st.session_state.pdf_file)
        st.session_state.vectorstore = create_vectorstore(docs)
        st.success("PDF Loaded Successfully!")


# ---------------------------
# ❌ REMOVED Ollama
# llm = Ollama(model="llama3")
# ---------------------------


# ---------------------------
# ✅ NEW SMART ANSWER
# ---------------------------

def smart_answer(prompt, context):
    try:
        response = generator(prompt)[0]["generated_text"]
        answer = response.strip()

        if not answer or len(answer) < 10:
            raise ValueError("Weak answer")

    except:
        sentences = re.split(r'(?<=[.!?]) +', context)
        answer = " ".join(sentences[:3])

    return answer


# ---------------------------
# ✅ NEW HIGHLIGHT
# ---------------------------

def get_best_match(answer, pdf_text):
    answer_sentences = re.split(r'(?<=[.!?]) +', answer)
    pdf_sentences = re.split(r'(?<=[.!?]) +', pdf_text)

    best_score = 0
    best_sentence = ""

    for a in answer_sentences:
        for p in pdf_sentences:
            score = SequenceMatcher(None, a.lower(), p.lower()).ratio()
            if score > best_score:
                best_score = score
                best_sentence = p

    return best_sentence


def highlight_exact(pdf_source, answer):

    if isinstance(pdf_source, str):
        doc = fitz.open(pdf_source)
    else:
        pdf_source.seek(0)
        doc = fitz.open(stream=pdf_source.read(), filetype="pdf")

    for page in doc:
        text = page.get_text()

        best_sentence = get_best_match(answer, text)

        if best_sentence:
            areas = page.search_for(best_sentence)

            for area in areas:
                highlight = page.add_highlight_annot(area)
                highlight.update()

    output = "highlighted_output.pdf"
    doc.save(output)
    doc.close()

    return output


# ---------------------------
# FIGURE EXTRACTION
# ---------------------------

def show_figure(pdf_source, figure_number):

    if isinstance(pdf_source, str):
        doc = fitz.open(pdf_source)
    else:
        pdf_source.seek(0)
        doc = fitz.open(stream=pdf_source.read(), filetype="pdf")

    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text()

        if re.search(rf"(?:Figure|Fig\.?)\s*{figure_number}\b", text, re.IGNORECASE):

            images = page.get_images()

            if images:
                xref = images[0][0]
                base_image = doc.extract_image(xref)
                return base_image["image"]

    return None


# ---------------------------
# CHAT INPUT
# ---------------------------

query = st.chat_input("Ask a question...")

if query:

    st.session_state.chat_history.append({"role": "You", "type": "text", "content": query})

    figure_match = re.search(r'(?:figure|fig\.?|image)\s*(\d+(\.\d+)?)', query, re.IGNORECASE)

    if figure_match and st.session_state.pdf_file:

        fig_number = figure_match.group(1)
        image_bytes = show_figure(st.session_state.pdf_file, fig_number)

        if image_bytes:
            st.session_state.chat_history.append({
                "role": "AI",
                "type": "image",
                "content": image_bytes,
                "caption": f"Figure {fig_number}"
            })

            explanation = smart_answer(f"Explain Figure {fig_number}", "")
            st.session_state.chat_history.append({
                "role": "AI",
                "type": "text",
                "content": f"🖼️ {explanation}"
            })

        else:
            st.session_state.chat_history.append({"role": "AI", "type": "text", "content": "Figure not found."})

    else:

        if st.session_state.vectorstore is None:

            st.session_state.chat_history.append({"role": "AI", "type": "text", "content": "Upload PDF first."})

        else:

            retriever = st.session_state.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 2}
            )

            results = retriever.invoke(query)

            pages = sorted(set([doc.metadata.get("page") for doc in results]))

            context = "\n\n".join([doc.page_content for doc in results])

            if context.strip():

                prompt = f"""
Answer the question using the context below.

Give:
- Short Answer
- Simple Explanation

Context:
{context}

Question:
{query}

Answer:
"""

                answer = smart_answer(prompt, context)

                # ✅ highlight added
                highlighted_pdf = highlight_exact(st.session_state.pdf_file, answer)

            else:
                answer = "Answer not found."

            if pages:
                answer += f"\n\n📄 Source: Page(s) {', '.join(map(str, pages))}"

            st.session_state.chat_history.append({"role": "AI", "type": "text", "content": answer})

            # ✅ download highlight
            if 'highlighted_pdf' in locals():
                with open(highlighted_pdf, "rb") as f:
                    st.download_button("📄 Download Highlighted PDF", f)


# ---------------------------
# DISPLAY CHAT
# ---------------------------

st.markdown("### 💬 Chat")

for msg in st.session_state.chat_history:

    role = "user" if msg["role"] == "You" else "assistant"

    with st.chat_message(role):
        if msg["type"] == "text":
            st.write(msg["content"])
        elif msg["type"] == "image":
            st.image(msg["content"], caption=msg["caption"])


# ---------------------------
# DOWNLOAD CHAT
# ---------------------------

if st.session_state.chat_history:

    conversation = ""

    for msg in st.session_state.chat_history:
        if msg["type"] == "text":
            conversation += f"{msg['role']}: {msg['content']}\n\n"
        elif msg["type"] == "image":
            conversation += f"{msg['role']}: [Image: {msg['caption']}]\n\n"

    st.download_button("⬇ Download Chat", conversation, file_name="chat.txt")