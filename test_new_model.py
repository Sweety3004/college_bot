import os
from google import genai

api_key = "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"

try:
    client = genai.Client(api_key=api_key)
    # Search for Flash Lite or Flash
    models = [m.name for m in client.models.list() if "flash" in m.name.lower()]
    print(f"Flash models: {models}")
    
    # Try the most likely candidate for 2026
    target_model = "gemini-2.5-flash" # Common standard naming
    if f"models/{target_model}" not in models and target_model not in models:
        # Fallback to whatever is first in the list
        target_model = models[0].replace("models/", "")
    
    print(f"Testing model: {target_model}")
    response = client.models.generate_content(model=target_model, contents="Hello, respond with 'System Ready'")
    print(f"Response: {response.text.strip()}")
except Exception as e:
    print(f"Error: {e}")
