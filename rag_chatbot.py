import streamlit as st
import re
import fitz
import os
import time
import numpy as np
import io
import base64
import uuid
from PIL import Image
from pypdf import PdfReader # Keep for metadata if needed, but using fitz for text
# Heavy imports moved inside functions for memory efficiency
# from langchain...
# import torch
# from transformers ...
import hashlib
import json
import shutil
import gc

# ---------------------------
# INITIALIZATION & SETTINGS
# ---------------------------

os.environ["TOKENIZERS_PARALLELISM"] = "false"
st.set_page_config(page_title="College AI Pro", layout="wide", page_icon="🎓")

# GLASSMORPHISM CSS
st.markdown("""
<style>
/* Main Container - Premium Slate Theme */
.stApp {
    background: #f8fafc;
    font-family: 'Inter', -apple-system, sans-serif;
}

/* Centered Layout */
[data-testid="stVerticalBlock"] > [style*="flex-direction: column"] > [data-testid="stVerticalBlock"] {
    max-width: 850px;
    margin: 0 auto;
    padding-top: 2rem;
}

/* Sidebar Branding */
section[data-testid="stSidebar"] {
    background: white !important;
    border-right: 1px solid #f1f5f9;
}

/* Chat Layout - Image 2 Style */
.chat-row {
    display: flex;
    margin-bottom: 24px;
    align-items: flex-start;
    gap: 15px;
}

.user-row {
    flex-direction: row-reverse;
}

.user-bubble {
    background: white;
    color: #1e293b;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    border: 1px solid #f1f5f9;
    max-width: 85%;
}

.assistant-bubble {
    background: white;
    color: #1e293b;
    border-radius: 12px;
    padding: 24px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
    border: 1px solid #f1f5f9;
    width: 100%;
}

.user-icon-container {
    background: #ef4444; /* Red for User */
    color: white;
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
}

.assistant-icon-container {
    background: #f59e0b; /* Orange for Assistant */
    color: white;
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
}

.message-text {
    font-size: 1rem;
    line-height: 1.6;
    color: #1e293b;
}

/* Figures */
.figure-container {
    background: #ffffff;
    border-radius: 12px;
    padding: 4px;
    margin-bottom: 20px;
    border: 1px solid #f1f5f9;
}

/* Source Reference */
.sources-tag {
    margin-top: 15px;
    padding-top: 12px;
    border-top: 1px solid #f8fafc;
    color: #64748b;
}

.download-box {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 4px 8px;
    margin-left: 8px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
}

/* Header UI */
.header-container {
    text-align: center;
    margin-bottom: 40px;
}
.main-title {
    font-size: 2.2rem;
    font-weight: 900;
    color: #0f172a;
    letter-spacing: -0.02em;
}

/* Custom button overrides for premium feel */
button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid #e2e8f0 !important;
    color: #64748b !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
}
button[kind="secondary"]:hover {
    border-color: #3b82f6 !important;
    color: #3b82f6 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# MODEL WRAPPER (FOR T5 5.3.0)
# ---------------------------

class Text2TextPipelineWrapper:
    def __init__(self, model_name):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def __call__(self, prompt, **kwargs):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen_params = ["max_new_tokens", "temperature", "do_sample", "top_p", "top_k", "num_beams"]
        gen_kwargs = {k: v for k, v in kwargs.items() if k in gen_params}
        
        outputs = self.model.generate(**inputs, **gen_kwargs)
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return [{"generated_text": generated_text}]

@st.cache_resource
def load_llm():
    # Switching back to flan-t5-small to save disk space and use existing cache (0.00MB free reported)
    return Text2TextPipelineWrapper("google/flan-t5-small")

# llm = load_llm() # Moved inside smart_generate for faster startup

# ---------------------------
# SESSION MANAGEMENT
# ---------------------------

if "sessions" not in st.session_state:
    st.session_state.sessions = {"Chat 1": []}
if "current_chat" not in st.session_state:
    st.session_state.current_chat = "Chat 1"
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_files" not in st.session_state:
    st.session_state.pdf_files = []
if "recent_queries" not in st.session_state:
    st.session_state.recent_queries = []
if "edit_msg_index" not in st.session_state:
    st.session_state.edit_msg_index = None

# ---------------------------
# CORE FUNCTIONS (PDF & RAG)
# ---------------------------

def load_pdfs(files):
    from langchain_core.documents import Document
    docs = []
    for f in files:
        f.seek(0)
        # Use PyMuPDF (fitz) for much faster text extraction
        doc = fitz.open(stream=f.read(), filetype="pdf")
        for i, page in enumerate(doc):
            text = page.get_text()
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"page": i+1, "source": f.name}
                ))
    return docs

@st.cache_resource
def load_embeddings():
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': device}
    )

VECTOR_STORE_PATH = "vectorstore_db"

def get_vectorstore(uploaded_files):
    """
    Load or create a FAISS vectorstore. 
    Only processes NEW files using a manifest of hashes.
    """
    if not os.path.exists(VECTOR_STORE_PATH):
        os.makedirs(VECTOR_STORE_PATH)

    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    manifest_path = os.path.join(VECTOR_STORE_PATH, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

    # Calculate hashes for uploaded files
    new_files = []
    current_manifest = {}
    for f in uploaded_files:
        f_hash = hashlib.md5(f.getvalue()).hexdigest()
        current_manifest[f.name] = f_hash
        if f.name not in manifest or manifest[f.name] != f_hash:
            new_files.append(f)

    embeddings = load_embeddings()
    vectorstore = None
    
    # Load existing if available
    if os.path.exists(os.path.join(VECTOR_STORE_PATH, "index.faiss")):
        from langchain_community.vectorstores import FAISS
        vectorstore = FAISS.load_local(VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)

    if not new_files:
        return vectorstore

    # Process new files in small batches to save memory
    st.write(f"📝 Processing {len(new_files)} new file(s) in batches...")
    new_docs = load_pdfs(new_files)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(new_docs)
    
    # Process in batches of 50 to avoid MemoryError
    batch_size = 50
    status_text = st.empty()
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i + batch_size]
        status_text.text(f"Processing batch {i//batch_size + 1}/{(len(splits)-1)//batch_size + 1}...")
        
        if vectorstore:
            vectorstore.add_documents(batch)
        else:
            vectorstore = FAISS.from_documents(batch, embeddings)
        
        # Explicitly free memory
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
            
    status_text.empty()
    
    # Save updated vectorstore and manifest
    vectorstore.save_local(VECTOR_STORE_PATH)
    with open(manifest_path, "w") as f:
        json.dump(current_manifest, f)
        
    return vectorstore

def extract_image_from_pdf(pdf_files, page_num, fig_label=None):
    """
    Attempt to find and extract a relevant figure. 
    If fig_label is provided (e.g. '2.3'), it searches all PDFs for 'Figure 2.3' first.
    It uses bounding box logic to extract the exact requested figure instead of just the largest on the page.
    """
    try:
        target_doc = None
        target_page_idx = page_num - 1
        caption_rect = None
        
        # 1. If fig_label is provided, search for the correct page across all PDFs
        if fig_label:
            # We strip whitespace entirely for a robust match against arbitrary PDF spacing ("Figure 1 . 9")
            search_label = re.sub(r'\s+', '', str(fig_label).lower())
            target_str1 = f"figure{search_label}"
            target_str2 = f"fig{search_label}"
            target_str3 = f"fig.{search_label}"
            
            for f in pdf_files:
                f.seek(0)
                doc = fitz.open(stream=f.read(), filetype="pdf")
                for i in range(len(doc)):
                    page = doc[i]
                    blocks = page.get_text("dict").get("blocks", [])
                    for b in blocks:
                        if "lines" in b:
                            # Reconstruct text of the block to check if it's a caption
                            block_text = " ".join([
                                "".join([s.get("text", "") for s in l.get("spans", [])])
                                for l in b.get("lines", [])
                            ]).strip()
                            
                            stripped_block = re.sub(r'\s+', '', block_text.lower())
                            
                            is_match = False
                            # Must strictly start with the prefix to avoid matching body text references
                            if stripped_block.startswith(target_str1) or stripped_block.startswith(target_str2) or stripped_block.startswith(target_str3):
                                is_match = True
                                
                            if is_match:
                                target_doc = doc
                                target_page_idx = i
                                # Use the block's bounding box directly; this avoids search_for failing due to spaces
                                caption_rect = fitz.Rect(b["bbox"])
                                break
                    if target_doc: break
                if target_doc: break
        
        # 2. Fallback
        if not target_doc:
            if fig_label:
                # If they asked for a specific figure and we couldn't find its caption, we MUST NOT show a random figure.
                return None
            
            # If no fig_label requested, fallback to the current retrieved page
            if pdf_files:
                f = pdf_files[0]
                f.seek(0)
                target_doc = fitz.open(stream=f.read(), filetype="pdf")
                if target_page_idx >= len(target_doc): target_page_idx = 0
            else:
                return None

        page = target_doc[target_page_idx]
        
        # 3. Extract the exact figure based on caption bounding box
        best_image_bytes = None
        
        if caption_rect:
            # Method A: Try to find a bitmap image strictly associated with this caption
            image_info_list = page.get_image_info(xrefs=True)
            if image_info_list:
                best_img_info = None
                min_distance = float('inf')
                
                for img_info in image_info_list:
                    # Ignore tiny icons/artifacts
                    if img_info["width"] < 50 or img_info["height"] < 50:
                        continue
                        
                    bbox = fitz.Rect(img_info["bbox"])
                    
                    # Usually, figures are located ABOVE their captions. Calculate distance.
                    # Positive distance means image is above the caption.
                    distance_y = caption_rect.y0 - bbox.y1
                    
                    # If the image is overlapping or directly above the caption (within 300 points)
                    if -50 <= distance_y <= 300: 
                        # Prefer the one closest to the caption
                        if abs(distance_y) < min_distance:
                            min_distance = abs(distance_y)
                            best_img_info = img_info
                
                if best_img_info:
                    xref = best_img_info["xref"]
                    pix = target_doc.extract_image(xref)
                    best_image_bytes = pix["image"]
            
            # Method B: If no associated bitmap image found (e.g. vector diagram),
            # crop a region of the page strictly above the caption rectangle.
            if not best_image_bytes:
                crop_rect = fitz.Rect(
                    0, 
                    max(0, caption_rect.y0 - 250), # 250 points above is safer than 450 to avoid capturing huge regions
                    page.rect.width,               # Full width
                    caption_rect.y1 + 10           # 10 points below caption
                )
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=crop_rect)
                best_image_bytes = pix.tobytes()
                
            if best_image_bytes:
                return best_image_bytes
        
        # 4. Global Fallback: If no caption was found (or if all above failed), just get largest image
        images = page.get_images(full=True)
        combined_images = []
        for img_info in images:
            xref = img_info[0]
            pix = target_doc.extract_image(xref)
            if pix["width"] > 100 and pix["height"] > 100:
                combined_images.append({
                    "image": pix["image"],
                    "width": pix["width"],
                    "height": pix["height"]
                })
        
        if combined_images:
            best_img = max(combined_images, key=lambda x: x["width"] * x["height"])
            return best_img["image"]
            
        # Refusing to rasterize entire page text blocks as an image if no figure is found
        return None

    except Exception as e:
        print(f"Extraction error: {e}")
        return None


def _split_query_sections(query):
    # support semicolon/newline-separated sub-queries
    if "\n" in query or ";" in query or "|" in query:
        raw_parts = re.split(r"[\n;|]+", query)
        return [part.strip() for part in raw_parts if part.strip()]
    return [query.strip()]


def smart_generate(prompt, context, target_pages=None, is_figure=False, topic_hint=None):
    """
    Generate a ChatGPT-style response based on PDF context.
    - prompt: User's query.
    - context: Retrieved text from PDF.
    - target_pages: List of specific pages requested.
    - is_figure: True if explaining an image.
    - topic_hint: Specific topic if requested from a certain page.
    """
    safe_context = context[:15000] if len(context) > 15000 else context
    sections = _split_query_sections(prompt)
    api_key = os.environ.get("GOOGLE_API_KEY") or "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"
    answers = []
    
    # 🎯 ChatGPT-Style System Instruction
    system_instruction = """You are an AI Academic Expert Partner, similar to ChatGPT.
Your primary knowledge source is the provided PDF context, but you should also bring in your vast general knowledge to provide a comprehensive, natural, and helpful experience.

🎯 BEHAVIOR RULES:
- Use a natural, conversational, and fluid tone. Avoid being overly formal or robotic.
- Synthesize information into a cohesive narrative. Don't just list facts; explain the 'why' and 'how'.
- If the answer is in the PDF, prioritize it. If not, use your internal knowledge but clearly state that you are doing so.
- For all query types (analysis, comparison, creative prompt, summary), respond with the same high-quality, expert synthesis.
- Use Markdown (bold, lists, headers) to make the text readable but keep it feeling like a single natural response.
- NEVER use headers like "Answer:" or "Explanation:" for general queries.

✨ SPECIAL CASE:
- ONLY for "Figure [X.X]" or "Fig [X.X]" requests, start with "Explanation: Summarize Fig [X.X] as follows: " and then provide the synthesized caption/analysis.
"""

    # Intent-Specific Tweaks
    intent_instruction = ""
    if is_figure:
        intent_instruction = """
        SPECIAL CASE: FIGURE EXPLANATION
        1. Describe what the figure represents.
        2. Detail the key components shown.
        3. Explain how it works (the process or logic).
        Provide a very detailed walkthrough of the figure.
        """
    elif target_pages and len(target_pages) > 1:
        intent_instruction = f"""
        SPECIAL CASE: MULTI-PAGE SUMMARY
        The user requested a summary across pages {target_pages}.
        Read the content from all specified pages, combine the information, and provide a clear summarized explanation.
        """
    elif target_pages and topic_hint:
        intent_instruction = f"""
        SPECIAL CASE: TOPIC ON SPECIFIC PAGE
        The user wants to know about '{topic_hint}' from page {target_pages[0]}.
        Find this topic on the page and explain only this topic. 
        IGNORE all other unrelated content on the page.
        """

    for section in sections:
        if api_key:
            from google import genai
            client = genai.Client(api_key=api_key)
            full_prompt = f"{system_instruction}\n{intent_instruction}\n\nContext:\n{safe_context}\n\nUser Question: {section}\n\nAssistant Response:"
            
            # Try multiple models with retry on quota errors
            models_to_try = ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash-8b"]
            answer_text = None
            
            for model_name in models_to_try:
                for attempt in range(2):  # 2 attempts per model
                    try:
                        response = client.models.generate_content(model=model_name, contents=full_prompt)
                        answer_text = response.text.strip()
                        break  # Success — exit retry loop
                    except Exception as e:
                        err_str = str(e)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            break  # Move to next model immediately to avoid blocking
                        elif "404" in err_str or "NOT_FOUND" in err_str:
                            break  # Model doesn't exist, try next
                        else:
                            answer_text = f"Gemini Error: {err_str}"
                            break
                if answer_text:
                    break  # Got a successful answer, stop trying models
            
            # If all Gemini models failed, fall back to local LLM
            if not answer_text:
                api_key = None  # Signal to use local fallback below
                
        if not api_key:
            # 🏠 LOCAL FALLBACK — smart PDF context summarizer
            if safe_context and len(safe_context.strip()) > 20:
                context_text = safe_context.strip()
                # Clean up whitespace and formatting artifacts
                context_text = re.sub(r'\n{2,}', '\n\n', context_text)
                context_text = re.sub(r' {2,}', ' ', context_text)
                
                # Remove Page, Chapter, Figure, and Explanation markers
                context_text = re.sub(r'(?:FIG\s*U\s*RE|FIGURE|Fig\.?)\s*\d+[\.\d]*:?\s*', '', context_text, flags=re.IGNORECASE)
                context_text = re.sub(r'(?:Page|Pg\.?)\s*\d+:?\s*', '', context_text, flags=re.IGNORECASE)
                context_text = re.sub(r'(?:Chapter|Ch\.?|Chap\.?)\s*\d+:?\s*', '', context_text, flags=re.IGNORECASE)
                context_text = re.sub(r'Explanation:?\s*', '', context_text, flags=re.IGNORECASE)

                
                # Split into sentences for fine-grained dedup
                raw_sentences = re.split(r'(?<=[.!?])\s+', context_text)
                raw_sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 15]
                
                # Deduplicate: keep a sentence only if it's not too similar to one already kept
                seen_keys = set()
                unique_sentences = []
                for s in raw_sentences:
                    # Normalize for comparison: lowercase, strip punctuation, take first 60 chars
                    key = re.sub(r'[^a-z0-9 ]', '', s.lower())[:60]
                    if key not in seen_keys:
                        seen_keys.add(key)
                        unique_sentences.append(s)
                
                # Score sentences by keyword overlap with the query
                query_lower = section.lower()
                query_words = set(re.findall(r'\w{3,}', query_lower))  # words with 3+ chars
                scored = []
                for s in unique_sentences:
                    s_words = set(re.findall(r'\w{3,}', s.lower()))
                    overlap = len(query_words & s_words)
                    scored.append((overlap, s))
                scored.sort(key=lambda x: x[0], reverse=True)
                
                # Pick the top most relevant sentences (concise: ~5-8 sentences)
                best = [s for _, s in scored[:8] if len(s) > 20]
                
                if best:
                    # Join into a flowing paragraph
                    answer_text = ' '.join(best)
                    # Final grammar cleanup
                    answer_text = re.sub(r'\s+', ' ', answer_text).strip()
                    answer_text = re.sub(r'\s([.,;:!?])', r'\1', answer_text)
                else:
                    # Fallback: first 800 chars of clean context
                    answer_text = ' '.join(unique_sentences)[:800].strip()
                
                answer_text = f"Based on your course material:\n\n{answer_text}"
            else:
                answer_text = "I couldn't find relevant content in the uploaded PDFs for this query. Please try rephrasing your question or check that the right PDF is uploaded."
            
        if not answer_text or len(answer_text) < 5:
            answer_text = "I'm sorry, I couldn't generate a helpful answer. This might happen if the PDF context is very short or the API is unavailable. Please check your GOOGLE_API_KEY."
            
        answers.append({"query": section, "answer": answer_text})
        
    return answers

# ---------------------------
# SIDEBAR UI
# ---------------------------

with st.sidebar:
    # API Key Management
    current_key = os.environ.get("GOOGLE_API_KEY") or "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"
    if current_key == "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0":
        st.success("✅ Built-in Gemini API Key Active", icon="🚀")
    elif current_key:
        st.success("✅ Custom Gemini API Key Active", icon="🚀")
    else:
        user_api_key = st.text_input("🔑 Enter Gemini API Key", type="password")
        if user_api_key:
            os.environ["GOOGLE_API_KEY"] = user_api_key
            st.rerun()
        else:
            st.warning("⚠️ Using local model (lower quality). Add an API key for ChatGPT-like performance.", icon="🤖")
    
    st.markdown('<div style="color: #6b7280; font-size: 0.9rem; margin-bottom: 10px;">Upload Course PDFs</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload Course PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    
    if uploaded:
        st.session_state.pdf_files = uploaded
        
        # Build or Update Brain
        if st.session_state.vectorstore is None or any(f.name not in st.session_state.get('processed_files', []) for f in uploaded):
            with st.spinner("🚀 Building Brain..."):
                st.session_state.vectorstore = get_vectorstore(uploaded)
                st.session_state.processed_files = [f.name for f in uploaded]
                st.success("Library Ready!")
                
        st.divider()
        
        for f in uploaded:
            size_mb = len(f.getvalue()) / (1024 * 1024)
            st.markdown(f"""
                <div class="file-list-item">
                    <div class="file-info">
                        <div class="file-icon">📄</div>
                        <div>
                            <div class="file-name">{f.name}</div>
                            <div class="file-size">{size_mb:.1f}MB</div>
                        </div>
                    </div>
                    <div style="cursor: pointer; color: #9ca3af;">✕</div>
                </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="sidebar-header">Chat History</div>', unsafe_allow_html=True)
    
    if st.button("➕ New Chat", use_container_width=True):
        new_name = f"Chat {len(st.session_state.sessions) + 1}"
        st.session_state.sessions[new_name] = []
        st.session_state.current_chat = new_name
        st.rerun()

    for chat_name in list(st.session_state.sessions.keys()):
        if st.button(f"📍 {chat_name}", key=f"btn_{chat_name}", use_container_width=True):
            st.session_state.current_chat = chat_name
            st.rerun()
        if st.session_state.current_chat == chat_name and len(st.session_state.sessions) > 1:
            if st.button("🗑️", key=f"del_{chat_name}"):
                del st.session_state.sessions[chat_name]
                st.session_state.current_chat = list(st.session_state.sessions.keys())[0]
                st.rerun()

# ---------------------------
# MAIN PAGE UI
# ---------------------------

st.markdown("""
<div class="header-container">
    <div class="main-title">🎓 AI Academic Assistant</div>
    <div style="color: #64748b; font-size: 0.9rem; margin-top: 5px;">Your intelligent local campus companion for course PDFs & figures.</div>
</div>
""", unsafe_allow_html=True)

# Recent Queries Display removed as per user request to avoid redundancy

if not st.session_state.pdf_files:
    st.info("You can ask general questions or upload a PDF for course-specific answers.", icon="💡")

current_history = st.session_state.sessions[st.session_state.current_chat]

# Display Chat History
for i, msg in enumerate(current_history):
    is_user = msg["role"] == "user"
    icon = "👤" if is_user else "🤖"
    icon_container = "user-icon-container" if is_user else "assistant-icon-container"
    bubble_class = "user-bubble" if is_user else "assistant-bubble"
    
    # Use columns for the side-by-side layout (Icon + Bubble)
    # Icon is small (~40px), Bubble takes the rest
    if is_user:
        col_content, col_icon = st.columns([0.9, 0.1])
        with col_icon:
            st.markdown(f'<div class="{icon_container}">{icon}</div>', unsafe_allow_html=True)
        with col_content:
            st.markdown(f'<div class="{bubble_class}"><div class="message-text">{msg["content"]}</div></div>', unsafe_allow_html=True)
            ec1, ec2, ec3 = st.columns([0.06, 0.06, 0.88])
            with ec1:
                if st.button("✏️", key=f"edit_h_{i}", help="Edit this question"):
                    # Remove this user message and its assistant response (if any)
                    original_content = current_history[i]["content"]
                    # Remove assistant response after this message if it exists
                    if i + 1 < len(current_history) and current_history[i + 1]["role"] == "assistant":
                        current_history.pop(i + 1)
                    current_history.pop(i)
                    st.session_state.edit_msg_index = original_content
                    st.rerun()
            with ec2:
                if st.button("🗑️", key=f"del_user_{i}", help="Delete this question"):
                    # Remove this user message and its assistant response
                    if i + 1 < len(current_history) and current_history[i + 1]["role"] == "assistant":
                        current_history.pop(i + 1)
                    current_history.pop(i)
                    st.rerun()
    else:
        col_icon, col_content = st.columns([0.1, 0.9])
        with col_icon:
            st.markdown(f'<div class="{icon_container}">{icon}</div>', unsafe_allow_html=True)
        with col_content:
            # Unified bubble content to fix nesting issues in Streamlit
            img_html = ""
            if "image" in msg and msg["image"]:
                img_base64 = base64.b64encode(msg["image"]).decode()
                img_html = f'<img src="data:image/png;base64,{img_base64}" style="width: 100%; border-radius: 8px; margin-bottom: 15px; border: 1px solid #f1f5f9;">'
            
            full_text = ""
            if "multi_content" in msg:
                full_text = "\n\n".join([p["answer"] for p in msg["multi_content"]])
            elif "content" in msg:
                full_text = msg["content"]
            
            content_html = f'<div class="{bubble_class}">{img_html}<div class="message-text">{full_text}</div>'
            
            if "sources" in msg:
                content_html += f'<div class="sources-tag"><b>Sources:</b> {msg["sources"]} (pages: {msg.get("pages", "N/A")})</div>'
            
            content_html += "</div>"
            st.markdown(content_html, unsafe_allow_html=True)
            
            if not is_user and "sources" in msg:
                c1, c2, c3 = st.columns([0.1, 0.1, 0.8])
                with c1:
                    if st.button("🗑️", key=f"del_h_{i}"):
                        current_history.pop(i)
                        st.rerun()
                with c2:
                    st.download_button("💾", data=full_text, file_name=f"msg_{i}.txt", key=f"dl_h_{i}")


st.markdown('<div style="margin-bottom: 20px;"></div>', unsafe_allow_html=True)

# Chat Input
if query := st.chat_input("Ask about your course..."):
    # Update Recent Queries
    if query not in st.session_state.recent_queries:
        st.session_state.recent_queries.append(query)
        
    # User Message
    current_history.append({"role": "user", "content": query})
    st.rerun()

# Handle edit mode: show editable text area with the original question
if st.session_state.edit_msg_index is not None:
    edited_query = st.text_area("✏️ Edit your question:", value=st.session_state.edit_msg_index, key="edit_text_area")
    col_submit, col_cancel, _ = st.columns([0.15, 0.15, 0.7])
    with col_submit:
        if st.button("✅ Submit", key="submit_edit", use_container_width=True):
            st.session_state.edit_msg_index = None
            current_history.append({"role": "user", "content": edited_query})
            st.rerun()
    with col_cancel:
        if st.button("❌ Cancel", key="cancel_edit", use_container_width=True):
            st.session_state.edit_msg_index = None
            st.rerun()

# Logic for handling new query
if current_history and current_history[-1]["role"] == "user":
    if len(current_history) == 1 or current_history[-2]["role"] != "assistant":
        last_query = current_history[-1]["content"]
        
        # Split into sub-questions (supports ; | and newline separators)
        sub_questions = _split_query_sections(last_query)
        
        with st.chat_message("assistant"):
            all_answers = []
            all_images = []
            all_pages = set()
            all_sources = set()
            all_fig_info = []
            all_context_parts = []
            
            with st.status(f"🔍 Analyzing {len(sub_questions)} question(s)...", expanded=True) as status:
                for q_idx, sub_q in enumerate(sub_questions):
                    if len(sub_questions) > 1:
                        st.write(f"**Question {q_idx + 1}/{len(sub_questions)}:** {sub_q}")
                    
                    # 1. Page & Figure Detection (per sub-question)
                    page_pattern = r"(?:page|pg|p\.|pages|pgs|pp\.)\s*(?:numbers?|nos?\.?)?\s*(\d+(?:\s*(?:,|\band\b|&)\s*\d+)*)"
                    fig_pattern = r"(?:fig|figure|diagram)s?\s*(\d+(?:\.\d+)?(?:\s*(?:,|\band\b|&)\s*\d+(?:\.\d+)?)*)"
                    
                    page_matches = re.findall(page_pattern, sub_q, re.I)
                    fig_matches = re.findall(fig_pattern, sub_q, re.I)
                    
                    target_pages = []
                    for p_group in page_matches:
                        target_pages.extend([int(p) for p in re.findall(r"\d+", p_group)])
                    target_pages = sorted(list(set(target_pages)))
                    
                    target_figures = []
                    for f_group in fig_matches:
                        target_figures.extend(re.findall(r"\d+(?:\.\d+)?", f_group))
                    
                    # 2. Filtered Retrieval (per sub-question)
                    st.write(f"Retrieving content...")
                    results = []
                    if st.session_state.vectorstore:
                        if target_pages:
                            all_docs = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 30}).invoke(sub_q)
                            results = [d for d in all_docs if d.metadata.get("page") in target_pages]
                            if not results:
                                results = all_docs[:5]
                            results.sort(key=lambda x: 0 if x.metadata.get("page") in target_pages else 1)
                        else:
                            results = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 10}).invoke(sub_q)
                    
                    context = " ".join([d.page_content for d in results])
                    all_context_parts.append(context)
                    
                    # 3. Figure Extraction (per sub-question)
                    image_blob = None
                    if target_figures or any(kw in sub_q.lower() for kw in ["figure", "fig", "image", "diagram", "show", "illustrate"]):
                        st.write("Extracting figures...")
                        fig_label = target_figures[0] if target_figures else None
                        ref_page = target_pages[0] if target_pages else (results[0].metadata["page"] if results else 1)
                        image_blob = extract_image_from_pdf(st.session_state.pdf_files, ref_page, fig_label=fig_label)
                    
                    if image_blob:
                        all_images.append(image_blob)
                        fig_page = target_pages[0] if target_pages else (results[0].metadata["page"] if results else 1)
                        all_fig_info.append(f"🖼️ Figure extracted from Page {fig_page}")
                    
                    # 4. Generate answer for this sub-question
                    st.write("Synthesizing answer...")
                    custom_prompt = sub_q
                    if target_figures:
                        custom_prompt += f" (Explain Figures {', '.join(target_figures)})."
                    
                    topic_hint = None
                    if target_pages:
                        topic_match = re.search(r"explain\s+(.+?)\s+from\s+page", sub_q, re.I)
                        if topic_match:
                            topic_hint = topic_match.group(1).strip()
                    
                    is_fig_query = bool(image_blob)
                    answers_list = smart_generate(custom_prompt, context, target_pages=target_pages, is_figure=is_fig_query, topic_hint=topic_hint)
                    
                    for ans in answers_list:
                        all_answers.append(ans)
                    
                    pages = sorted(list(set([d.metadata["page"] for d in results]))) if results else []
                    sources = list(set([d.metadata["source"] for d in results])) if results else []
                    all_pages.update(pages)
                    all_sources.update(sources)
                
                status.update(label=f"✅ {len(sub_questions)} question(s) answered!", state="complete")
            
            # Aggregate final display values
            pages_str = ", ".join(map(str, sorted(all_pages))) if all_pages else "N/A"
            source_str = ", ".join(all_sources) if all_sources else "General Knowledge"
            combined_context = "\n\n---\n\n".join(all_context_parts)
            
            # Render response
            col_icon, col_content = st.columns([0.1, 0.9])
            with col_icon:
                st.markdown('<div class="assistant-icon-container">🤖</div>', unsafe_allow_html=True)
            with col_content:
                img_html = ""
                for img_blob in all_images:
                    img_base64 = base64.b64encode(img_blob).decode()
                    img_html += f'<img src="data:image/png;base64,{img_base64}" style="width: 100%; border-radius: 8px; margin-bottom: 15px; border: 1px solid #f1f5f9;">'
                
                # Build answer text with question headers for multi-question
                if len(all_answers) > 1:
                    parts = []
                    for idx, ans in enumerate(all_answers):
                        parts.append(f"### Question {idx + 1}: {ans['query']}\n\n{ans['answer']}")
                    full_ans = "\n\n---\n\n".join(parts)
                else:
                    full_ans = all_answers[0]["answer"] if all_answers else "No answer generated."
                
                content_html = f'<div class="assistant-bubble">{img_html}<div class="message-text">{full_ans}</div><div class="sources-tag"><b>Sources:</b> {source_str} (pages: {pages_str})</div></div>'
                st.markdown(content_html, unsafe_allow_html=True)
                
                for fi in all_fig_info:
                    st.markdown(f"<div style='margin-top: 8px; font-size: 0.8rem; color: #10b981;'>{fi}</div>", unsafe_allow_html=True)
                
                c1, c2, c3 = st.columns([0.1, 0.1, 0.8])
                with c1:
                    st.button("🗑️", key="del_new", help="Delete message")
                with c2:
                    st.download_button("💾", data=full_ans, file_name="response.txt", key="dl_new")

            # Store in history
            history_entry = {
                "role": "assistant",
                "multi_content": all_answers,
                "sources": source_str,
                "pages": pages_str,
                "image": all_images[0] if all_images else None,
                "fig_info": ", ".join(all_fig_info),
                "context": combined_context
            }
            current_history.append(history_entry)
            st.rerun()

        with st.chat_message("assistant"):
            with st.status("🔍 Analyzing Query & Context...", expanded=True) as status:
                
                # 1. Page & Figure Detection (Robust)
                page_pattern = r"(?:page|pg|p\.|pages|pgs|pp\.)\s*(?:numbers?|nos?\.?)?\s*(\d+(?:\s*(?:,|\band\b|&)\s*\d+)*)"
                fig_pattern = r"(?:fig|figure|diagram)s?\s*(\d+(?:\.\d+)?(?:\s*(?:,|\band\b|&)\s*\d+(?:\.\d+)?)*)"
                
                page_matches = re.findall(page_pattern, last_query, re.I)
                fig_matches = re.findall(fig_pattern, last_query, re.I)
                
                target_pages = []
                for p_group in page_matches:
                    target_pages.extend([int(p) for p in re.findall(r"\d+", p_group)])
                target_pages = sorted(list(set(target_pages)))
                
                target_figures = []
                for f_group in fig_matches:
                    target_figures.extend(re.findall(r"\d+(?:\.\d+)?", f_group))
                
                # 2. Filtered Retrieval
                st.write("Retrieving relevant academic content...")
                results = []
                if st.session_state.vectorstore:
                    if target_pages:
                        # Filter by page if mentioned - check top 30 to find match
                        all_docs = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 30}).invoke(last_query)
                        results = [d for d in all_docs if d.metadata.get("page") in target_pages]
                        
                        # If specific pages targetted but not found in semantic top 30, add them manually
                        # This ensures "Explain from page X" always gets page X content
                        if not results:
                            # Fallback: get ANY content from those pages
                            # We can't easily query by metadata with current retriever directly without a filter
                            # So we use the results we found or if empty, we might need a better query
                            results = [d for d in all_docs if d.metadata.get("page") in target_pages]
                            if not results:
                                results = all_docs[:5] # Fallback to top k
                        
                        # Sort results so target pages are first
                        results.sort(key=lambda x: 0 if x.metadata.get("page") in target_pages else 1)
                    else:
                        results = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 10}).invoke(last_query)
                
                context = " ".join([d.page_content for d in results])
                
                # 3. Figure Extraction Logic
                image_blob = None
                if target_figures or any(kw in last_query.lower() for kw in ["figure", "fig", "image", "diagram", "show", "illustrate"]):
                    st.write("Extracting figures...")
                    # Use the first target fig if available, else first page
                    fig_label = target_figures[0] if target_figures else None
                    ref_page = target_pages[0] if target_pages else (results[0].metadata["page"] if results else 1)
                    image_blob = extract_image_from_pdf(st.session_state.pdf_files, ref_page, fig_label=fig_label)
                
                # 4. Accurate Generation
                st.write("Synthesizing expert explanation...")
                
                # Update prompt for better accuracy and 2-line fig explanation
                custom_prompt = last_query
                if target_figures:
                    custom_prompt += f" (Explain Figures {', '.join(target_figures)})."
                
                # Detect Topic Hint for specific page requests
                topic_hint = None
                if target_pages:
                    topic_match = re.search(r"explain\s+(.+?)\s+from\s+page", last_query, re.I)
                    if topic_match:
                        topic_hint = topic_match.group(1).strip()
                
                is_fig_query = bool(image_blob)
                
                answers_list = smart_generate(custom_prompt, context, target_pages=target_pages, is_figure=is_fig_query, topic_hint=topic_hint)
                
                # Check if we should mention figure extraction
                fig_info = ""
                if image_blob:
                    fig_page = target_pages[0] if target_pages else (results[0].metadata["page"] if results else 1)
                    fig_info = f"<div style='margin-top: 8px; font-size: 0.8rem; color: #10b981;'>🖼️ Figure extracted from Page {fig_page}</div>"
                
                pages = sorted(list(set([d.metadata["page"] for d in results]))) if results else []
                sources = list(set([d.metadata["source"] for d in results])) if results else []
                pages_str = ", ".join(map(str, pages)) if pages else "N/A"
                source_str = ", ".join(sources) if sources else "General Knowledge"
                status.update(label="✅ Analysis Complete", state="complete")

            # Rendering integrated bubble in new layout
            col_icon, col_content = st.columns([0.1, 0.9])
            with col_icon:
                st.markdown('<div class="assistant-icon-container">🤖</div>', unsafe_allow_html=True)
            with col_content:
                # Immediate response rendering with Base64
                img_html = ""
                if image_blob:
                    img_base64 = base64.b64encode(image_blob).decode()
                    img_html = f'<img src="data:image/png;base64,{img_base64}" style="width: 100%; border-radius: 8px; margin-bottom: 15px; border: 1px solid #f1f5f9;">'
                
                full_ans = "\n\n".join([p["answer"] for p in answers_list])
                
                content_html = f'<div class="assistant-bubble">{img_html}<div class="message-text">{full_ans}</div><div class="sources-tag"><b>Sources:</b> {source_str} (pages: {pages_str})</div></div>'
                st.markdown(content_html, unsafe_allow_html=True)
                
                c1, c2, c3 = st.columns([0.1, 0.1, 0.8])
                with c1:
                    st.button("🗑️", key="del_new", help="Delete message")
                with c2:
                    st.download_button("💾", data=full_ans, file_name="response.txt", key="dl_new")
                
                if fig_info: st.markdown(fig_info, unsafe_allow_html=True)

            # Store in history
                history_entry = {
                    "role": "assistant",
                    "multi_content": answers_list,
                    "sources": source_str,
                    "pages": pages_str,
                    "image": image_blob,
                    "fig_info": fig_info,
                    "context": context # Store for "exact explanation"
                }
            current_history.append(history_entry)
            st.rerun()
