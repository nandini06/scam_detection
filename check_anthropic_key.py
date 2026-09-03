import os

from dotenv import load_dotenv

load_dotenv()

key = os.getenv("ANTHROPIC_API_KEY")

if not key:
    print("ANTHROPIC_API_KEY not found.")
else:
    print("ANTHROPIC_API_KEY is configured.")
