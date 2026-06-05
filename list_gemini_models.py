# list_gemini_models.py

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

print("\nAvailable Gemini models:\n")

for model in client.models.list():
    print(model.name)
    print("  supported_actions:", getattr(model, "supported_actions", None))
    print("  supported_generation_methods:", getattr(model, "supported_generation_methods", None))
    print()