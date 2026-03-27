import os
from google import genai

api_key = "AIzaSyAdqvjusjHyNoPrYBlHzBMx3tyHe8cDiT0"

try:
    client = genai.Client(api_key=api_key)
    models = list(client.models.list())
    with open("full_models.txt", "w") as f:
        for m in models:
            f.write(m.name + "\n")
    print("Models written to full_models.txt")
except Exception as e:
    print(f"Error: {e}")
