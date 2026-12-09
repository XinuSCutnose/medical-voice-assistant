import os
import sys
import time
import argparse
from google import genai
from google.genai.errors import ServerError
from vector_store import store_chunks

MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]

def get_api_key() -> str:
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    return os.environ.get("GEMINI_API_KEY", "")

ai_client = genai.Client(api_key=get_api_key())

def generate_with_fallback(contents):
    for model_name in MODELS:
        for attempt in range(2):
            try:
                return ai_client.models.generate_content(
                    model=model_name,
                    contents=contents
                )
            except ServerError:
                print(f"[{model_name}] Busy (503), retrying...")
                time.sleep(2)
    raise RuntimeError("All Gemini models are temporarily busy.")

def chunk_text(text: str, prefix: str = "", chunk_size: int = 350, overlap: int = 70) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(f"{prefix}\n{chunk}" if prefix else chunk)
    return chunks

def ingest_patient_data(audio_path: str | None, notes_path: str | None, patient_id: str):
    all_chunks = []

    # 1. Transcribe Consultation Audio (if provided)
    if audio_path and os.path.exists(audio_path):
        print(f"[{patient_id}] Uploading {audio_path} to Gemini...")
        audio_file = ai_client.files.upload(file=audio_path)

        print(f"[{patient_id}] Transcribing consultation...")
        response = generate_with_fallback([
            "Transcribe this medical consultation accurately, keeping all medication names, dosages, timings, and doctor instructions intact.",
            audio_file
        ])
        transcript = response.text.strip()

        os.makedirs("data", exist_ok=True)
        transcript_path = os.path.join("data", f"transcript_{patient_id}.txt")
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        print(f"\n--- TRANSCRIPT ({patient_id}) ---\n{transcript}\n----------------------------------\n")
        all_chunks.extend(chunk_text(transcript, prefix="[SPOKEN CONSULTATION TRANSCRIPT]"))

    # 2. Read Doctor's Written Notes (if provided and exists)
    if notes_path and os.path.exists(notes_path):
        print(f"[{patient_id}] Reading doctor's notes from {notes_path}...")
        with open(notes_path, "r", encoding="utf-8") as f:
            notes_text = f.read().strip()

        if notes_text:
            print(f"\n--- DOCTOR'S NOTES ({patient_id}) ---\n{notes_text}\n-------------------------------------\n")
            all_chunks.extend(chunk_text(notes_text, prefix="[DOCTOR'S WRITTEN NOTES]"))

    if not all_chunks:
        raise FileNotFoundError("Neither audio file nor doctor's notes file was found.")

    print(f"Saving {len(all_chunks)} total chunks (transcript + notes) to ChromaDB under '{patient_id}'...")
    store_chunks(all_chunks, patient_id=patient_id)
    print(f"SUCCESS: '{patient_id}' is ready with both transcript and doctor's notes!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file",
        default=os.path.join("data", "consultation.mp3"),
        help="Path to audio file (pass 'none' to skip audio)"
    )
    parser.add_argument(
        "--notes",
        default=os.path.join("data", "doctor_notes.txt"),
        help="Path to doctor's written notes .txt"
    )
    parser.add_argument("--patient", default="patient_backup")
    args = parser.parse_args()

    audio_arg = None if args.file.lower() == "none" else args.file

    try:
        ingest_patient_data(audio_arg, args.notes, args.patient)
    except Exception as e:
        print(f"\nINGEST FAILED: {e}")
        sys.exit(1)