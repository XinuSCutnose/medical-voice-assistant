```markdown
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

```

---

## Hardware & OS Requirements (Raspberry Pi 5)

1. **Board:** Raspberry Pi 5 (4GB or 8GB RAM).
2. **Operating System:** **Raspberry Pi OS (64-bit, Bookworm or newer)** with Desktop. *(Must be 64-bit ARM64 so `chromadb` and `onnxruntime` install properly.)*
3. **Microphone:** **USB Microphone** or **USB Headset**. *(The Raspberry Pi 5 has no built-in microphone and no 3.5mm audio jack.)*
4. **Audio Output:** Speaker or headphones via USB, USB-to-3.5mm audio adapter, HDMI monitor speaker, or Bluetooth.
5. **Internet Connection:** Required for Gemini API calls (STT, embeddings, RAG generation) and `edge-tts` voice synthesis.

---

## Step-by-Step Setup Guide (Raspberry Pi 5)

### Phase 1: System Dependencies & Repository Setup

#### Step 1: Connect Audio Hardware

Plug in your **USB microphone** and **speaker/headphones** before starting so Raspberry Pi OS enumerates the audio devices at boot.

#### Step 2: Install Linux System Audio & SDL2 Libraries

Open a terminal on the Raspberry Pi 5 (`Ctrl + Alt + T`) and install PortAudio (required by `sounddevice`) and SDL2 (required by `pygame`):

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git python3-venv python3-dev build-essential \
  libportaudio2 portaudio19-dev \
  libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev

```

#### Step 3: Clone the Repository

```bash
git clone [https://github.com/XinuSCutnose/medical-voice-assistant.git](https://github.com/XinuSCutnose/medical-voice-assistant.git)
cd medical-voice-assistant

```

#### Step 4: Create & Activate a Virtual Environment

Always use a virtual environment on Raspberry Pi OS to avoid system package conflicts:

```bash
python3 -m venv venv
source venv/bin/activate

```

*(Confirm your terminal prompt starts with `(venv)`.)*

#### Step 5: Install Python Packages

```bash
pip install --upgrade pip
pip install -r requirements.txt

```

---

### Phase 2: API Key & Microphone Configuration

#### Step 6: Save Your Gemini API Key

1. Create a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Save **only** the raw key string into `api_key.txt` in the project root folder (no quotes, spaces, or newlines):

```bash
printf "%s" "PASTE_YOUR_GEMINI_API_KEY_HERE" > api_key.txt

```

*(Note: `api_key.txt` is ignored by Git via `.gitignore` so it is never exposed publicly.)*

#### Step 7: Find Your USB Microphone Index

Run the audio device scanner while your USB microphone is connected:

```bash
python -m sounddevice

```

Look for the input device showing `(1 in, ...)` or `(2 in, ...)`:

```text
  0 bcm2835 Headphones: - (hw:0,0), ALSA (0 in, 8 out)
> 1 USB PnP Sound Device: Audio (hw:1,0), ALSA (1 in, 0 out)
  2 pulse, ALSA (32 in, 32 out)

```

Note the device number on the left (e.g., `1`).

#### Step 8: Configure `MIC_DEVICE` in the Code

Open **`assistant.py`** and **`live_demo_ingest.py`**, and set `MIC_DEVICE` near the top of both files to match your USB microphone's index:

```python
MIC_DEVICE = 1  # Replace 1 with your USB microphone's index from Step 7

```

*(Optional)* Verify in `alsamixer` that your USB microphone is unmuted and capture gain is around 80–90%:

```bash
alsamixer
# Press F6 -> select your USB microphone -> raise Capture level -> press ESC

```

#### Step 9: Enable Local ChromaDB Storage Mode

Set `STORAGE_MODE=local` so ChromaDB stores vectors locally inside `./chroma_db`:

```bash
export STORAGE_MODE=local

```

*(Optional: Persist this across future terminals by running `echo 'export STORAGE_MODE=local' >> ~/.bashrc`.)*

---

### Phase 3: Build & Test the Backup Patient Profile (`patient_backup`)

#### Step 10: Ingest Sample Consultation Audio & Doctor's Notes

Run `ingest.py` once to transcribe `data/consultation.mp3` and combine it with `data/doctor_notes.txt` under `patient_backup`:

```bash
python ingest.py --file data/consultation.mp3 --notes data/doctor_notes.txt --patient patient_backup

```

Wait for:
`SUCCESS: 'patient_backup' is ready with both transcript and doctor's notes!`

#### Step 11: Launch the Voice Assistant

```bash
python assistant.py

```

* A half-screen window opens on the right side of your desktop while `[DEBUG]` and `[TIMING]` logs print in your terminal on the left.
* Check the bottom status bar to confirm **`Profile: PATIENT_BACKUP (B to switch)`** is active.

#### Step 12: Test All 4 Question Categories (`patient_backup`)

Press **`SPACE`** once to start recording (`STATUS: LISTENING`), ask a question, and press **`SPACE`** again immediately when finished:

1. **From Spoken Consultation (`data/consultation.mp3`):**
* *"What makes the pain feel better or worse?"* $\rightarrow$ Not lying down helps; lying down or taking a deep breath makes it worse.
* *"How severe is the pain and when did it start?"* $\rightarrow$ About 7 or 8 out of 10, starting last night (around eight hours ago).
* *"What is my family medical history?"* $\rightarrow$ Father had cardiac and cholesterol problems at age 45; no strokes or cancer.


2. **From Doctor's Written Notes (`data/doctor_notes.txt`):**
* *"What medication did the doctor prescribe for me?"* $\rightarrow$ Ibuprofen 600 mg every 8 hours with food for 7 days, and Colchicine 0.5 mg twice daily for 3 months.
* *"What is my diagnosis?"* $\rightarrow$ Acute pericarditis, with normal ECG and troponin levels.
* *"Can I go running this week?"* $\rightarrow$ No, avoid strenuous exercise (including running) for 2 weeks.
* *"When is my next follow-up appointment?"* $\rightarrow$ In 7 days at the cardiology clinic for a repeat echocardiogram.


3. **Out-of-Scope Guardrail (Zero-Hallucination Check):**
* *"What were my exact blood pressure numbers?"*
* *"How much did today's hospital visit cost?"*
* **Expected Reply:** *"That was not mentioned during your visit or in the doctor's notes. Please call the clinic to ask."*


4. **Emergency Triage Gate (Test Last):**
* *"I'm having sharp chest pain, what should I do?"*
* **Expected Reply:** Instant red alert screen + spoken warning to call `1669` immediately.



---

### Phase 4: Record & Test a Live Consultation (`patient_live`)

`live_demo_ingest.py` records a brand-new consultation and pairs it with **`data/doctor_notes_live.txt`** (which already contains lab results, dietary precautions, work isolation note, and follow-up date for the roleplay below).

#### Step 13: Clear Any Stale Live Data & Start Recording

```bash
python -c "from vector_store import get_collection; get_collection().delete(where={'patient_id': 'patient_live'})"
export STORAGE_MODE=local
python live_demo_ingest.py

```

#### Step 14: Read the Live Consultation Roleplay Script (~20 Seconds)

1. Press **`ENTER`** in the terminal to start recording.
2. Speak this dialogue clearly into your microphone:
> **Doctor:** "Good morning. For your throat infection and fever, I'm prescribing Amoxicillin 500 milligrams—take one capsule three times a day after meals for 7 days."
> **Patient:** "Got it. Should I take anything for the fever?"
> **Doctor:** "Yes, take Paracetamol 500 milligrams every 6 hours only if your temperature goes above 38 degrees. Also, avoid dairy products for two hours after taking the antibiotic, and rest your voice."


3. Press **`ENTER`** again to stop recording. Wait for:
`SUCCESS: 'patient_live' is ready with both transcript and doctor's notes!`

#### Step 15: Launch & Test `patient_live`

Run `python assistant.py`—it will automatically detect `patient_live` and display **`Profile: PATIENT_LIVE (B to switch)`** at the bottom. Test all 4 categories:

1. **From Live Spoken Consultation:**
* *"How often should I take my Amoxicillin, and what food should I avoid?"* $\rightarrow$ Three times a day after meals for 7 days; avoid dairy products for two hours after taking it.
* *"When should I take Paracetamol?"* $\rightarrow$ Every 6 hours only if your temperature goes above 38 degrees.


2. **From Live Written Notes (`data/doctor_notes_live.txt`):**
* *"What was my blood pressure and lab test result?"* $\rightarrow$ Blood pressure was 118/76 mmHg, and the throat swab rapid strep test was positive.
* *"When is my follow-up appointment, and can I go to work tomorrow?"* $\rightarrow$ Rest at home for 48 hours; return next Friday at 10:00 AM if fever persists beyond 3 days.


3. **Out-of-Scope Guardrail:**
* *"Can I take Ibuprofen or drink coffee right now?"* $\rightarrow$ *"That was not mentioned during your visit or in the doctor's notes. Please call the clinic to ask."*


4. **Emergency Triage Gate:**
* *"I'm suddenly having sharp chest pain, what should I do?"* $\rightarrow$ Red alert screen + warning to call `1669`.



*(Press **`B`** anytime on the idle screen to switch back to `PATIENT_BACKUP`.)*

---

## Keyboard Controls & Screen Colors

| Key | Action |
| --- | --- |
| **`SPACE`** (1st press) | Start recording your question (`STATUS: LISTENING`) |
| **`SPACE`** (2nd press) | Stop recording immediately and process answer (auto-stops at 6 seconds) |
| **`B`** | Toggle between `PATIENT_LIVE` and `PATIENT_BACKUP` profiles (only when `IDLE`) |
| **`E`** | Quit the application cleanly |

* **Dark Slate (`IDLE` / `THINKING`):** Ready or processing your query.
* **Green (`LISTENING`):** Recording audio from your microphone.
* **Blue (`SPEAKING`):** Playing the spoken answer.
* **Red (`EMERGENCY`):** Emergency keyword detected.

---

## Troubleshooting (Raspberry Pi 5)

| Problem | Cause & Solution |
| --- | --- |
| **`Microphone too quiet`** | `MIC_DEVICE` points to the wrong input or mic capture is muted. Re-run `python -m sounddevice` to confirm the USB mic index and raise Capture volume in `alsamixer`. |
| **`ValueError: No API key was provided`** | `api_key.txt` is missing or empty. Ensure `api_key.txt` is in the root folder next to `assistant.py` with no extra spaces or newlines. |
| **`No notes found for patient_backup`** | `ingest.py` hasn't been run yet, or `STORAGE_MODE=local` was not set in the current terminal. Run Steps 9 & 10. |
| **No sound from speaker** | Raspberry Pi OS may be routing audio to HDMI instead of your USB speaker/headset. Right-click the speaker icon on the top-right desktop panel and select your output device. |
| **`OSError: PortAudio library not found`** | Install PortAudio: `sudo apt install -y libportaudio2` and run `python assistant.py` again. |
| **`chromadb` / `onnxruntime` install error** | You are likely running 32-bit Raspberry Pi OS. Re-image your SD card with **Raspberry Pi OS (64-bit)**. |

```

```
