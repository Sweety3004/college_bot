from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

GEMINI_API_KEY = "AIzaSyAtP2dJC4UW6CFkSCpAqtDCQzU6NG0QwZo"

def load_default_pdf():
    print("Loading default PDF...")
    loader = PyPDFLoader("data/Robotic.pdf")
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from PDF")
    return documents

def process_pdfs(pdf_paths):
    documents = []
    for pdf in pdf_paths:
        loader = PyPDFLoader(pdf)
        documents.extend(loader.load())

    # Larger chunks to stay within API quota
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=300
    )
    docs = splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GEMINI_API_KEY
    )

    try:
        db = FAISS.from_documents(docs, embeddings)
        return db
    except Exception as e:
        print(f"Embedding Error: {e}")
        return None