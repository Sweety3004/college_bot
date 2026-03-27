import os
from google import genai

api_key = "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"

try:
    client = genai.Client(api_key=api_key)
    print("Listing ALL models...")
    models = list(client.models.list())
    for m in models:
        print(f"ID: '{m.name}'")
except Exception as e:
    print(f"Error: {e}")
