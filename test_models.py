import os
from google import genai

api_key = "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"

try:
    client = genai.Client(api_key=api_key)
    print("Listing models...")
    for m in client.models.list():
        print(f"Model: {m.name}, Supported Actions: {m.supported_actions}")
except Exception as e:
    print(f"Error: {e}")
