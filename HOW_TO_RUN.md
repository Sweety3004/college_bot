# 🎓 College AI Assistant - Run Guide

This project is a **Streamlit-based RAG (Retrieval-Augmented Generation) Chatbot** that allows you to chat with your Syllabus PDF using Google Gemini AI.

## 📋 Prerequisites
- **Python 3.9+** installed on your system.
- **Gemini API Key**: Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).

## 🚀 Quick Start (Windows)

### 1. Setup Virtual Environment
Open your terminal in the project folder and run:
```powershell
# Create virtual environment (if not already there)
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure API Key
The app requires a Google Gemini API key to function correctly.
- **Option A (Recommended)**: Open `app.py` and paste your key at line 24:
  ```python
  GEMINI_API_KEY = "YOUR_ACTUAL_API_KEY_HERE"
  ```
- **Option B**: Enter the key directly in the sidebar of the app after launching.

### 4. Run the Application
```powershell
# For the Professional version with new features (Multi-session, Image Extraction, Sources)
streamlit run rag_chatbot.py

# For the basic version (deprecated)
# streamlit run app.py
```

---

## 📂 Project Structure
- `rag_chatbot.py`: **Professional Version** (Recommended). Includes Multi-session chat, robust Image Extraction, and detailed Source Attribution.
- `app.py`: Basic Gemini-only version (Simplified UI).
- `data/`: Place your PDFs here (e.g., `Robotic.pdf`).
- `vectorstore/`: Local database storage for your PDF content.
- `figures/`: (Optional) Storage for extracted images and figures.

## 🛠️ Common Fixes
- **ModuleNotFoundError**: Ensure you have activated the `venv` and run `pip install -r requirements.txt`.
- **429 API Error**: This means you've hit the Gemini free-tier rate limit. The app will automatically wait and retry, but you might need to wait a few minutes.
- **PDF Not Found**: Ensure `Robotic.pdf` is in the `data/` folder or upload a new one using the sidebar.
