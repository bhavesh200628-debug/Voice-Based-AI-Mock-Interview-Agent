import os
import sys

# Load .env FIRST — before any other imports
from dotenv import load_dotenv
load_dotenv()

from ui import build_ui

def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("❌ Error: GROQ_API_KEY is not set.")
        print("   → Locally: add it to your .env file")
        print("   → On HF Spaces: add it in Settings → Secrets")
        sys.exit(1)

    print("========================================")
    print("   AI Mock Interview Agent (Gradio)     ")
    print("========================================")

    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)

if __name__ == "__main__":
    main()
