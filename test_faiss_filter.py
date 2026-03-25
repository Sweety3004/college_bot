import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

def test_filtering():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    docs = [
        Document(page_content="This is page 1", metadata={"page": 1, "source": "test.pdf"}),
        Document(page_content="This is page 2", metadata={"page": 2, "source": "test.pdf"}),
        Document(page_content="This is page 253 logic", metadata={"page": 253, "source": "test.pdf"}),
        Document(page_content="This is page 256 content", metadata={"page": 256, "source": "test.pdf"}),
    ]
    vectorstore = FAISS.from_documents(docs, embeddings)
    
    print("Searching for 'page' with filter page=253...")
    results = vectorstore.similarity_search("page", k=1, filter={"page": 253})
    for doc in results:
        print(f"Found: {doc.page_content} (Page: {doc.metadata['page']})")

    print("\nSearching for 'page' with filter lambda (page in [253, 256])...")
    # Some versions of FAISS in LangChain support a callable filter
    try:
        results = vectorstore.similarity_search("page", k=2, filter=lambda m: m.get("page") in [253, 256])
        for doc in results:
            print(f"Found: {doc.page_content} (Page: {doc.metadata['page']})")
    except Exception as e:
        print(f"Callable filter failed: {e}")

if __name__ == "__main__":
    test_filtering()
