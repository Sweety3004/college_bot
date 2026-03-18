import streamlit as st
import re
import fitz
import os
import time
import warnings
from pypdf import PdfReader

# Suppress annoying deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from google import genai


# ==================================================
# 🔑 PASTE YOUR GEMINI API KEY BELOW (between the "")
# Get your FREE key: https://aistudio.google.com/app/apikey
# ==================================================
GEMINI_API_KEY = "AIzaSyAtP2dJC4UW6CFkSCpAqtDCQzU6NG0QwZo"
# ==================================================


# ---------------------------
# PAGE SETTINGS
# ---------------------------

st.set_page_config(page_title="College AI Assistant", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #f7f9fc; }
    html, body, [class*="css"] { font-size: 1.15rem !important; }
    h1 { font-size: 2.5rem !important; }
    h2, h3 { font-size: 2rem !important; }
    .answer-block {
        background: #ffffff;
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 16px 20px;
        margin-top: 8px;
        line-height: 1.8;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🎓 College AI Assistant")
st.write("Ask questions from your Syllabus PDF")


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
# SIDEBAR — PDF SETTINGS
# ---------------------------

st.sidebar.header("📂 Settings")
st.sidebar.info("📖 Robotic.pdf")

uploaded_file = st.sidebar.file_uploader("Upload Custom PDF", type="pdf")

if uploaded_file:
    current_pdf_name = uploaded_file.name
    pdf_source = uploaded_file
else:
    current_pdf_name = "Robotic.pdf"
    pdf_path = r"C:\Users\sweet\college_bot\data\Robotic.pdf"
    pdf_source = pdf_path if os.path.exists(pdf_path) else None

if pdf_source is None and not uploaded_file:
    st.sidebar.error("⚠️ Robotic.pdf not found in data folder.")

if "current_pdf_name" not in st.session_state or st.session_state.current_pdf_name != current_pdf_name:
    st.session_state.current_pdf_name = current_pdf_name
    st.session_state.vectorstore = None
    st.session_state.pdf_file = pdf_source

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_history = []


# ---------------------------
# SIDEBAR — API KEY SETTINGS
# ---------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI Settings")

# Allow entering key from sidebar if not hardcoded above
sidebar_key = st.sidebar.text_input(
    "Enter Gemini API Key (optional)",
    type="password",
    placeholder="AIza...",
    help="If you haven't added your key in the code, enter it here."
)

# Use hardcoded key first; if not set, use sidebar key
active_key = GEMINI_API_KEY if (GEMINI_API_KEY and GEMINI_API_KEY != "PASTE_YOUR_KEY_HERE") else sidebar_key.strip()

if active_key:
    st.sidebar.success("✅ Gemini AI is active!")
else:
    st.sidebar.warning("⚠️ No API key — using basic text extraction.")
    st.sidebar.caption("Add your key above OR in the code at line 18.")

answer_mode = st.sidebar.radio(
    "📝 Answer Style",
    options=["Short Explanation", "Beginner-Friendly Explanation"],
    index=0,
    help="Short = 2-4 precise sentences | Beginner = detailed with examples"
)


# ---------------------------
# LOAD PDF TEXT
# ---------------------------

def load_pdf(file):
    reader = PdfReader(file)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            docs.append(Document(page_content=text, metadata={"page": i + 1}))
    return docs


# ---------------------------
# CREATE VECTOR DATABASE
# ---------------------------

def create_vectorstore(docs, api_key, pdf_name):
    folder_name = f"db_{re.sub(r'[^a-zA-Z0-9]', '_', pdf_name)}"
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    if os.path.exists(folder_name):
        try:
            return FAISS.load_local(folder_name, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            pass

    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)
    splits = splitter.split_documents(docs)
    
    batch_size = 100
    db = None
    progress_bar = st.progress(0, text="Creating Knowledge Base...")
    
    for i in range(0, len(splits), batch_size):
        batch = splits[i : i + batch_size]
        percentage = min(100, int((i / len(splits)) * 100))
        
        max_retries = 5
        for attempt in range(max_retries):
            try:
                progress_bar.progress(percentage, text=f"Processing segments {i} to {min(i+batch_size, len(splits))} of {len(splits)}...")
                if db is None:
                    db = FAISS.from_documents(batch, embeddings)
                else:
                    db.add_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    wait_time = (2 ** attempt) * 10 + 5 
                    progress_bar.progress(percentage, text=f"⚖️ System busy... cooling down for {wait_time}s (don't refresh)")
                    time.sleep(wait_time)
                else:
                    progress_bar.empty()
                    st.error(f"❌ Processing Error: {e}")
                    return None
        
        if i + batch_size < len(splits):
            time.sleep(2)
    
    progress_bar.empty()
    if db:
        db.save_local(folder_name)
    return db


# ---------------------------
# BUILD VECTORSTORE
# ---------------------------

if st.session_state.pdf_file and st.session_state.vectorstore is None and active_key:
    with st.spinner(f"Reading {st.session_state.current_pdf_name}... 📖"):
        docs = load_pdf(st.session_state.pdf_file)
        vs = create_vectorstore(docs, active_key, st.session_state.current_pdf_name)
        if vs:
            st.session_state.vectorstore = vs
            st.success(f"✅ {st.session_state.current_pdf_name} is ready for chat!")
        else:
            st.warning("⚠️ Processing paused due to system limits. Please refresh in a moment.")
elif not active_key:
    st.sidebar.warning("⚠️ Enter API Key to load PDF.")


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
# GENERATE AI ANSWER USING GEMINI
# Tries multiple model names to find one that works with your package version
# ---------------------------

def generate_ai_answer(question, context, mode, api_key):
    try:
        client = genai.Client(api_key=api_key)
        
        if mode == "Short Explanation":
            style_instruction = "Provide a SHORT and CONCISE answer in 3-5 sentences."
        else:
            style_instruction = "Provide a DETAILED, BEGINNER-FRIENDLY explanation with examples."

        prompt = f"""You are a STRICTOR College Subject Assistant. Use ONLY the provided PDF context.

### MANDATORY RULES:
1. USE ONLY THE PDF CONTEXT BELOW.
2. DO NOT USE OUTSIDE KNOWLEDGE.
3. If not in PDF, say: "I am sorry, but I couldn't find information about this in the provided syllabus PDF."

### STYLE: {style_instruction}

CONTEXT: {context}
QUESTION: {question}
ANSWER:"""

        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Gemini AI Error: {str(e)}"


# ---------------------------
# CLEAN FALLBACK: Format raw PDF text nicely when no Gemini key
# ---------------------------

def format_fallback_answer(question, context):
    """
    When no Gemini key is available, format the raw PDF context
    into a readable answer instead of dumping messy text.
    """
    # Clean whitespace
    lines = [line.strip() for line in context.split('\n') if line.strip()]

    # Remove very short noise lines (page numbers, headers etc.)
    lines = [l for l in lines if len(l) > 20]

    # Join cleaned lines
    cleaned = "\n\n".join(lines[:6])  # Show up to 6 meaningful chunks

    answer = (
        f"📄 **Relevant content from PDF for: \"{question}\"**\n\n"
        f"{cleaned}\n\n"
        f"---\n"
        f"💡 *For a proper AI-generated explanation, please add your Gemini API key in the sidebar or in the code.*"
    )
    return answer


# ---------------------------
# CHAT INPUT
# ---------------------------

query = st.chat_input("Ask a question about the Syllabus content")

if query:
    st.session_state.chat_history.append({"role": "You", "type": "text", "content": query})

    figure_match = re.search(r'(?:figure|fig\.?|image)\s*(\d+(\.\d+)?)', query, re.IGNORECASE)

    if figure_match and st.session_state.pdf_file:
        # --- FIGURE REQUEST ---
        fig_number = figure_match.group(1)
        image_bytes = show_figure(st.session_state.pdf_file, fig_number)

        if image_bytes:
            st.session_state.chat_history.append({
                "role": "AI", "type": "image",
                "content": image_bytes, "caption": f"Figure {fig_number}"
            })
        else:
            st.session_state.chat_history.append({
                "role": "AI", "type": "text",
                "content": f"❌ Figure {fig_number} was not found in the PDF."
            })

    else:
        # --- TEXT QUESTION ---
        if st.session_state.vectorstore is None:
            st.session_state.chat_history.append({
                "role": "AI", "type": "text",
                "content": "⚠️ PDF not loaded yet. Please wait or upload a PDF."
            })
        else:
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 6})
            results = retriever.invoke(query)

            pages = sorted(list(set([
                doc.metadata.get("page")
                for doc in results
                if "page" in doc.metadata and doc.metadata.get("page") is not None
            ])))

            context = "\n\n".join([doc.page_content for doc in results])

            if active_key and context.strip():
                # ✅ Gemini AI Answer
                answer = generate_ai_answer(query, context, answer_mode, active_key)
                answer = f"**[{answer_mode}]**\n\n{answer}"
            else:
                # 📄 Fallback: Formatted PDF Text (much cleaner than before)
                answer = format_fallback_answer(query, context)

            if pages:
                pages_str = ", ".join(map(str, pages))
                answer += f"\n\n*(Source: Page(s) {pages_str})*"

            st.session_state.chat_history.append({
                "role": "AI", "type": "text", "content": answer
            })


# ---------------------------
# DISPLAY CHAT
# ---------------------------

st.markdown("### 💬 Chat")

for msg in st.session_state.chat_history:
    role = "user" if msg["role"] == "You" else "assistant"
    with st.chat_message(role):
        if msg["type"] == "text":
            st.markdown(msg["content"])
        elif msg["type"] == "image":
            st.image(msg["content"], caption=msg.get("caption", "Figure"))


# ---------------------------
# DOWNLOAD CONVERSATION
# ---------------------------

if st.session_state.chat_history:
    conversation = ""
    for msg in st.session_state.chat_history:
        if msg["type"] == "text":
            conversation += f"{msg['role']}: {msg['content']}\n\n"
        elif msg["type"] == "image":
            conversation += f"{msg['role']}: [Extracted Image: {msg.get('caption', 'Figure')}]\n\n"

    st.download_button(
        "⬇ Download Conversation",
        conversation,
        file_name="chat_history.txt"
    )
