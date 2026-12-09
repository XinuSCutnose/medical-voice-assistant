import os
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
from ingest import ingest_patient_data

# Replace None with your working microphone index from `python -m sounddevice` (e.g., 1)
MIC_DEVICE = None
SAMPLE_RATE = 16000
LIVE_AUDIO_PATH = os.path.join("data", "live_consultation.wav")
LIVE_NOTES_PATH = os.path.join("data", "doctor_notes_live.txt")

if MIC_DEVICE is not None:
    sd.default.device = (MIC_DEVICE, None)

def record_and_ingest():
    input("Press ENTER to START recording the live consultation...")
    print("RECORDING... Speak the doctor-patient script now. Press ENTER to STOP.")

    frames = []
    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        input()

    print("Recording stopped. Processing audio...")
    if not frames:
        raise RuntimeError("No audio frames captured.")

    audio_data = np.concatenate(frames, axis=0)
    max_amp = int(np.max(np.abs(audio_data)))
    print(f"[DEBUG] Live Mic Peak Volume: {max_amp} / 32767")

    if max_amp < 400:
        raise RuntimeError("Microphone volume too low. Check MIC_DEVICE index.")

    # Normalize audio volume for crisp stage transcription
    normalized = np.clip(audio_data.astype(np.float32) * (26000.0 / max_amp), -32768, 32767).astype(np.int16)
    write(LIVE_AUDIO_PATH, SAMPLE_RATE, normalized)

    # Transcribe live audio + combine with live doctor's notes under 'patient_live'
    notes_to_use = LIVE_NOTES_PATH if os.path.exists(LIVE_NOTES_PATH) else None
    ingest_patient_data(LIVE_AUDIO_PATH, notes_to_use, patient_id="patient_live")

if __name__ == "__main__":
    try:
        record_and_ingest()
    except Exception as e:
        print(f"\nLIVE DEMO RECORDING/INGEST FAILED: {e}")
        print("Do not worry—assistant.py will automatically use 'patient_backup'.")