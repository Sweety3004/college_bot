from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import os
import time

GEMINI_API_KEY = "AIzaSyAtP2dJC4UW6CFkSCpAqtDCQzU6NG0QwZo"

# Step 1: Load the PDF file
print("Loading PDF...")
loader = PyPDFLoader("data/Robotic.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages from PDF")

# Step 2: Split text into smaller chunks
print("Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=3000,
    chunk_overlap=300
)
docs = text_splitter.split_documents(documents)
print(f"Total chunks created: {len(docs)}")

# Step 3: Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

# Step 4: Create FAISS vector database with manual batching and retries
print("Creating FAISS vector database (with robust retries)...")
batch_size = 100
db = None

for i in range(0, len(docs), batch_size):
    batch = docs[i : i + batch_size]
    max_retries = 5
    for attempt in range(max_retries):
        try:
            print(f"Processing segments {i} to {min(i+batch_size, len(docs))} of {len(docs)}...")
            if db is None:
                db = FAISS.from_documents(batch, embeddings)
            else:
                db.add_documents(batch)
            break
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 10 + 5
                print(f"⚖️ System busy... waiting {wait_time}s")
                time.sleep(wait_time)
            else:
                print(f"❌ Error: {e}")
                exit(1)
    if i + batch_size < len(docs):
        time.sleep(2)

# Step 5: Save vector database locally
if db:
    db.save_local("vectorstore")
    print("✅ Vector database created and saved successfully!")