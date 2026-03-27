import sys
import os
from unittest.mock import MagicMock

# Mock streamlit before importing the chatbot
sys.modules['streamlit'] = MagicMock()
import streamlit as st

# Mock other components if necessary
import rag_chatbot

def test_prompts():
    print("Testing system instruction...")
    # This is a bit tricky since it's inside smart_generate
    # I'll just check if the code change is as expected
    with open('rag_chatbot.py', 'r', encoding='utf-8') as f:
        content = f.read()
        if "Your primary knowledge source is the provided PDF context (if available)" in content:
            print("✅ System instruction updated.")
        else:
            print("❌ System instruction NOT updated.")
            
        if "General Knowledge" in content:
            print("✅ UI for general knowledge updated.")
        else:
            print("❌ UI for general knowledge NOT updated.")

if __name__ == "__main__":
    test_prompts()
