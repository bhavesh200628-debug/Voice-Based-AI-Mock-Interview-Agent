import os
import tempfile
from groq import Groq
from gtts import gTTS


def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment. Add it to .env locally or Secrets on HF Spaces.")
    return Groq(api_key=api_key)


def speech_to_text(audio_file_path: str) -> str:
    """
    Converts an audio file to text using Groq Whisper.
    Returns a clean transcript or a safe fallback message on failure.
    """
    if not audio_file_path:
        return ""

    try:
        client = get_groq_client()
        with open(audio_file_path, "rb") as file:
            transcription = client.audio.transcriptions.create(
                file=(os.path.basename(audio_file_path), file.read()),
                model="whisper-large-v3",
                response_format="text"
            )

        result = transcription.strip() if isinstance(transcription, str) else str(transcription).strip()
        if not result:
            return "I couldn't hear anything clearly. Could you please repeat that?"
        return result

    except Exception as e:
        print(f"[STT Error] {e}")
        return "I'm sorry, I couldn't process your audio. Could you please try speaking again?"


def text_to_speech(text: str) -> str:
    """
    Converts text to speech using gTTS (no OS dependencies).
    Returns the path to a temporary MP3 file, or None on failure.
    """
    if not text:
        return None

    # Truncate to avoid very long TTS audio
    text = text[:500]

    try:
        tts = gTTS(text=text, lang='en', slow=False)
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print(f"[TTS Error] {e}")
        return None
