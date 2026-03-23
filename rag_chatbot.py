import streamlit as st
import re
import fitz
import os
import time
import numpy as np

from pypdf import PdfReader
def cosine_similarity_lite(v1, v2):
    # Lightweight replacement for sklearn to save RAM
    v1 = np.array(v1).reshape(1, -1)
    v2 = np.array(v2)
    norm1 = np.linalg.norm(v1, axis=1, keepdims=True)
    norm2 = np.linalg.norm(v2, axis=1, keepdims=True)
    return np.dot(v1, v2.T) / (np.dot(norm1, norm2.T) + 1e-9)

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

# --- Local Assistant (No API Key Required) ---

# ---------------------------
# PAGE SETTINGS + UI
# ---------------------------

st.set_page_config(page_title="College AI Pro", layout="wide", page_icon="🎓")

# --- Premium Global Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    :root {
        --primary: #2563eb;
        --bg-gradient: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        --glass: rgba(255, 255, 255, 0.7);
    }

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: var(--bg-gradient);
    }
    
    /* Responsive Container */
    .block-container {
        max-width: 950px !important;
        padding-top: 2rem !important;
        padding-bottom: 5rem !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    .session-item {
        padding: 10px;
        border-radius: 8px;
        margin-bottom: 5px;
        cursor: pointer;
        transition: all 0.2s;
        border: 1px solid transparent;
    }
    
    .session-item:hover {
        background-color: #f1f5f9;
        border-color: #cbd5e1;
    }

    .active-session {
        background-color: #e0f2fe !important;
        border-color: #7dd3fc !important;
        font-weight: 600;
    }

    /* Chat Styling */
    .stChatMessage {
        background: var(--glass) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 20px !important;
        padding: 20px !important;
        margin-bottom: 15px !important;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07) !important;
    }

    .instruction-msg {
        background: #fff9db;
        padding: 15px;
        border-radius: 12px;
        border-left: 5px solid #fab005;
        margin-bottom: 20px;
        text-align: center;
        font-weight: 600;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }

    /* Subtle Message Controls */
    .msg-controls {
        display: flex;
        gap: 8px;
        margin-top: 5px;
        opacity: 0.4;
        transition: opacity 0.3s;
    }
    .msg-controls:hover { opacity: 1; }
    
    .stButton button {
        border: none !important;
        background: transparent !important;
        padding: 5px 10px !important;
        color: #64748b !important;
    }
    .stButton button:hover {
        color: var(--primary) !important;
        background: rgba(37, 99, 235, 0.1) !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# MODEL Lazy Loading
# ---------------------------

@st.cache_resource
def load_model():
    import torch
    from transformers import pipeline
    model_id = "Qwen/Qwen2.5-0.5B-Instruct" 
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-generation",
        model=model_id,
        device=device,
        trust_remote_code=True,
        model_kwargs={"dtype": torch.float32, "low_cpu_mem_usage": True}
    )

generator = load_model()

# ---------------------------
# SESSION MANAGEMENT (PRO)
# ---------------------------

if "sessions" not in st.session_state:
    st.session_state.sessions = {
        "active_id": "Chat 1",
        "all_chats": {"Chat 1": []}
    }

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_files" not in st.session_state:
    st.session_state.pdf_files = None

# Current Chat List Helper
def get_current_chat():
    return st.session_state.sessions["all_chats"][st.session_state.sessions["active_id"]]

# ---------------------------
# SIDEBAR (PRO)
# ---------------------------

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3413/3413535.png", width=60)
    st.title("Settings")
    
    # PDF Uploader
    uploaded_files = st.file_uploader(
        "Upload Course PDFs", type="pdf", accept_multiple_files=True, help="PDFs will be indexed locally for secure retrieval."
    )
    
    # Check if files changed to trigger rebuild
    if uploaded_files != st.session_state.pdf_files:
        st.session_state.pdf_files = uploaded_files
        st.session_state.vectorstore = None
        st.toast("📂 Files updated. Re-indexing...", icon="🔄")

    st.divider()
    
    # --- Multi-Session Hub ---
    st.subheader("Chat History")
    
    if st.button("➕ New Chat", use_container_width=True):
        new_id = f"Chat {len(st.session_state.sessions['all_chats']) + 1}"
        st.session_state.sessions["all_chats"][new_id] = []
        st.session_state.sessions["active_id"] = new_id
        st.rerun()

    for chat_id in reversed(list(st.session_state.sessions["all_chats"].keys())):
        is_active = (chat_id == st.session_state.sessions["active_id"])
        if st.button(f"{'📍 ' if is_active else '💬 '} {chat_id}", key=f"btn_{chat_id}", use_container_width=True, type="secondary" if not is_active else "primary"):
            st.session_state.sessions["active_id"] = chat_id
            st.rerun()

# ---------------------------
# CORE LOGIC (KEEP OLD LOGIC)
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

@st.cache_resource
def create_vectorstore(docs):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(splits, embeddings)

if st.session_state.pdf_files and st.session_state.vectorstore is None:
    with st.spinner("Processing Documents..."):
        docs = load_multiple_pdfs(st.session_state.pdf_files)
        st.session_state.vectorstore = create_vectorstore(docs)
        st.toast("✅ Documents Indexed Successfully!", icon='🎉')

def smart_answer(prompt, context):
    try:
        context = re.sub(r'\s+', ' ', context).strip()
        full_prompt = f"""<|im_start|>system
You are a professional College Academic Assistant. Use ONLY the provided context to answer the user's question. 
If the information is not in the context, politely state that. 
Answer concisely but comprehensively. Use bullet points for lists.
<|im_end|>
<|im_start|>user
Context: {context}

Question: {prompt}
<|im_end|>
<|im_start|>assistant
"""
        result = generator(
            full_prompt, max_new_tokens=512, temperature=0.3, do_sample=True, repetition_penalty=1.1, 
            pad_token_id=generator.tokenizer.eos_token_id
        )[0]["generated_text"]
        return result.split("<|im_start|>assistant")[-1].replace("<|im_end|>", "").strip()
    except Exception as e:
        return f"⚠️ Generation error: {str(e)}"

def show_figure(pdf_files, fig_num):
    try:
        if not pdf_files: return None
        for file in pdf_files:
            file.seek(0)
            file_bytes = file.read()
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            for page in doc:
                # 1. Try precise matches first
                patterns = [f"Figure {fig_num}", f"Fig. {fig_num}", f"Fig {fig_num}", f"Figure:{fig_num}"]
                matches = []
                for p in patterns:
                    matches = page.search_for(p)
                    if matches: break
                
                # 2. Fallback: Search for just the number if it's unique enough or preceded by "Fig"
                if not matches:
                    text_blocks = page.get_text("blocks")
                    for b in text_blocks:
                        if re.search(rf"(Figure|Fig)\s*[:.-]?\s*{fig_num}", b[4], re.I):
                            matches = [fitz.Rect(b[:4])]
                            break
                
                if not matches: continue
                label_rect = matches[0]
                images = page.get_image_info()
                best_image_pix, min_dist = None, float('inf')
                for img in images:
                    img_rect = fitz.Rect(img["bbox"])
                    dist = abs(label_rect.y0 - img_rect.y1)
                    if dist < min_dist:
                        min_dist, xref = dist, img.get("xref", 0)
                        if xref > 0:
                            try: best_image_pix = doc.extract_image(xref)["image"]
                            except: continue
                if not best_image_pix or min_dist > 150:
                    crop_rect = fitz.Rect(0, label_rect.y0 - 450, page.rect.width, label_rect.y1 + 50)
                    crop_rect.intersect(page.rect)
                    return page.get_pixmap(clip=crop_rect, matrix=fitz.Matrix(2, 2)).tobytes("png")
                return best_image_pix
        return None
    except: return None

def typewriter(text):
    placeholder = st.empty()
    out = ""
    for ch in text:
        out += ch
        placeholder.markdown(out + "▌")
        time.sleep(0.005)
    placeholder.markdown(text)

# ---------------------------
# MAIN INTERFACE (PRO)
# ---------------------------

st.markdown("<h1 style='text-align: center;'>🎓 AI Academic Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #64748b; margin-top: -15px;'>Your intelligent local campus companion for course PDFs & figures.</p>", unsafe_allow_html=True)

# Initial Instruction Message
if not get_current_chat() and not st.session_state.pdf_files:
    st.markdown('<div class="instruction-msg">👉 Please upload a PDF before asking questions.</div>', unsafe_allow_html=True)

# DISPLAY CHAT (With Selective Controls)
for idx, msg in enumerate(get_current_chat()):
    role = "user" if msg["role"] == "You" else "assistant"
    with st.chat_message(role):
        if msg["type"] == "text":
            st.markdown(msg["content"]) # We skip typewriter for history to be fast
        elif msg["type"] == "image":
            st.image(msg["content"], caption=msg.get("caption", ""))
        
        # --- Selective Message Controls (Subtle) ---
        c1, c2, c3 = st.columns([1, 1, 15]) # Increased widths to prevent overlap
        with c1:
            if st.button("🗑️", key=f"del_{idx}_{st.session_state.sessions['active_id']}", help="Delete this message"):
                get_current_chat().pop(idx)
                st.rerun()
        with c2:
            if msg["type"] == "text":
                st.download_button("📥", data=msg["content"], file_name=f"msg_{idx}.txt", key=f"dl_{idx}_{st.session_state.sessions['active_id']}", help="Download this message")

# CHAT INPUT
query = st.chat_input("Ask about your course...")

if query:
    current_chat = get_current_chat()
    current_chat.append({"role": "You", "type": "text", "content": query})

    if st.session_state.vectorstore is None:
        current_chat.append({"role": "AI", "type": "text", "content": "PDF not detected. Please upload via sidebar."})
        st.rerun()
    else:
        with st.status("🔍 Intelligent Search...") as status:
            fig_match = re.search(r"(?:show|fig\.?)\s*([\d\.]+)", query, re.IGNORECASE)
            
            if fig_match:
                fig_num = fig_match.group(1)
                fig_bytes = show_figure(st.session_state.pdf_files, fig_num)
                if fig_bytes:
                    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 2})
                    fig_results = retriever.invoke(f"Figure {fig_num}")
                    fig_ctx = " ".join([d.page_content for d in fig_results])
                    explanation = smart_answer(f"Explain Fig {fig_num} in 3 points", fig_ctx)
                    
                    current_chat.append({"role": "AI", "type": "image", "content": fig_bytes, "caption": f"Fig {fig_num}"})
                    current_chat.append({"role": "AI", "type": "text", "content": f"**Explanation:**\n{explanation}"})
                    status.update(label="Ready!", state="complete")
                    st.rerun()
            
            # Normal Answer
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
            results = retriever.invoke(query)
            context = " ".join([d.page_content for d in results])
            answer = smart_answer(query, context)
            
            current_chat.append({"role": "AI", "type": "text", "content": answer})
            status.update(label="Ready!", state="complete")
            st.rerun()