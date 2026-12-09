# Voice-First Post-Consultation Medical Assistant

A grounded, voice-interactive medical visit assistant powered by **Google Gemini** and **ChromaDB**. Patients can ask spoken questions after a doctor's appointment and receive spoken answers derived **strictly** from the doctor's spoken consultation transcript and written clinical notes—with zero external hallucination and instant emergency keyword triage.

---

## System Overview & Key Features

* **Dual-Source Grounded RAG:** Indexes both `[SPOKEN CONSULTATION TRANSCRIPT]` (transcribed from audio) and `[DOCTOR'S WRITTEN NOTES]` (read from clinical `.txt` notes) into ChromaDB under isolated patient profiles.
* **Strict Zero-Hallucination Guardrail:** Temperature is locked to `0.0`, and the system prompt forbids pulling outside medical knowledge from the internet or LLM training data. If a detail is not in the visit transcript or written notes, it replies: *"That was not mentioned during your visit or in the doctor's notes. Please call the clinic to ask."*
* **Emergency Triage Gate:** Scans every transcribed question for high-risk phrases (`chest pain`, `can't breathe`, `shortness of breath`, `bleeding`, `faint`, `numbness`, `stroke`, `heart attack`, `1669`, `911`) before querying the LLM, immediately triggering a red alert screen and emergency voice warning.
* **Dual Patient Profiles (`patient_backup` & `patient_live`):** Keeps pre-loaded demo data safe while allowing live consultation recording during presentations, with instant switching via the **`B`** key.
* **Low-Latency Voice Pipeline:** Streams normalized WAV bytes directly in memory (`types.Part.from_bytes`), supports push-to-stop recording (`SPACE`), and synthesizes natural speech with `edge-tts`.

---

## Project Structure

```text
medical-voice-assistant/
├── assistant.py               # Main Pygame UI, voice recorder, Gemini STT/RAG, and edge-tts playback
├── ingest.py                  # Transcribes audio & indexes transcript + written notes into ChromaDB
├── live_demo_ingest.py        # Records live consultation audio & indexes into 'patient_live'
├── vector_store.py            # ChromaDB storage manager, Gemini embeddings, and similarity search
├── requirements.txt           # Python dependencies
├── api_key.example.txt        # Template showing where to save your Gemini API key
├── .gitignore                 # Excludes api_key.txt, venv/, chroma_db/, and temporary audio files
└── data/
    ├── consultation.mp3       # Sample recorded doctor-patient consultation (backup patient)
    ├── doctor_notes.txt       # Written clinical notes for 'patient_backup'
    └── doctor_notes_live.txt  # Written clinical notes paired with the 'patient_live' roleplay script
