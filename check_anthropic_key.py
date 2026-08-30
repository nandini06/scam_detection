import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("QWEN_API_KEY")

if key is None:
    print("QWEN_API_KEY not found.")
else:
    print("QWEN_API_KEY found.")
    print("Starts with:", key[:8])
    print("Ends with:", key[-6:])
    print("Length:", len(key))