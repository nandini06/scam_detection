# test_gemini_minimal.py

import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

response = client.models.generate_content(
    model="gemini-2.5-flash-lite",
    contents='Return only this JSON: {"label": "SAFE"}',
    config=types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
    ),
)

print(response.text)
print(json.loads(response.text))