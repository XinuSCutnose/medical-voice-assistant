import io
import os
import re
import time
import asyncio
import threading
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import pygame
import edge_tts
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from vector_store import query_consultation, get_collection, STORAGE_MODE

# --- CONFIGURATION ---
# Replace None with your microphone index from `python -m sounddevice` (e.g., 1)
MIC_DEVICE = None
SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 6
TTS_VOICE = "en-US-AriaNeural"
MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]

if MIC_DEVICE is not None:
    sd.default.device = (MIC_DEVICE, None)

EMERGENCY_KEYWORDS = [
    r"chest pain", r"can't breathe", r"cannot breathe", r"shortness of breath",
    r"bleeding", r"faint", r"numbness", r"stroke", r"heart attack", r"1669", r"911"
]

def get_api_key() -> str:
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    return os.environ.get("GEMINI_API_KEY", "")

ai_client = genai.Client(api_key=get_api_key())

def detect_initial_patient() -> str:
    """Use 'patient_live' if available in ChromaDB, otherwise fall back to 'patient_backup'."""
    try:
        col = get_collection()
        live_docs = col.get(where={"patient_id": "patient_live"})
        if live_docs and live_docs.get("ids"):
            return "patient_live"
    except Exception:
        pass
    return "patient_backup"

active_patient = detect_initial_patient()
state = "IDLE"
stop_recording_flag = False
display_text = "Press SPACE to ask a question."

def generate_fast(contents, system_instruction=None):
    """Calls Gemini with minimal config + 503 fallback."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0
    )
    for model_name in MODELS:
        for attempt in range(2):
            try:
                return ai_client.models.generate_content(
                    model=model_name,
                    config=config,
                    contents=contents
                )
            except ServerError:
                print(f"[{model_name}] Busy (503), switching/retrying...")
                time.sleep(0.5)
    raise RuntimeError("AI servers temporarily busy. Please try again.")

def check_emergency(text: str) -> bool:
    text_lower = text.lower()
    return any(re.search(pattern, text_lower) for pattern in EMERGENCY_KEYWORDS)

async def _generate_tts_file(text: str, output_file: str = "reply.mp3"):
    communicate = edge_tts.Communicate(text, TTS_VOICE, rate="-5%")
    await communicate.save(output_file)

def speak_text(text: str):
    global state
    t0 = time.time()
    output_file = "reply.mp3"

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_generate_tts_file(text, output_file))
    finally:
        loop.close()
    print(f"[TIMING] TTS audio generated in {time.time() - t0:.2f}s")

    state = "SPEAKING"
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(output_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
    finally:
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()
        # Release the Windows audio device so sounddevice never freezes on the next turn
        pygame.mixer.quit()

def record_until_stopped() -> np.ndarray:
    """Records up to MAX_RECORD_SECONDS, stopping early if user presses SPACE again."""
    global stop_recording_flag
    stop_recording_flag = False
    frames = []

    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    start_time = time.time()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        while not stop_recording_flag and (time.time() - start_time) < MAX_RECORD_SECONDS:
            time.sleep(0.05)

    if not frames:
        return np.zeros((SAMPLE_RATE, 1), dtype="int16")
    return np.concatenate(frames, axis=0)

def process_voice_interaction():
    global state, display_text
    try:
        state = "LISTENING"
        display_text = "Listening... Speak now.\n(Press SPACE again when done)"
        recording = record_until_stopped()

        max_amp = int(np.max(np.abs(recording)))
        print(f"\n[DEBUG] Active Profile: {active_patient}")
        print(f"[DEBUG] Mic Peak Volume: {max_amp} / 32767")
        if max_amp < 400:
            display_text = "Microphone too quiet.\nCheck mic or speak closer."
            time.sleep(2.0)
            return

        # Normalize volume and encode WAV directly in RAM
        normalized = np.clip(
            recording.astype(np.float32) * (26000.0 / max_amp),
            -32768,
            32767
        ).astype(np.int16)
        wav_buffer = io.BytesIO()
        write(wav_buffer, SAMPLE_RATE, normalized)
        wav_bytes = wav_buffer.getvalue()

        state = "THINKING"
        display_text = "Checking your doctor's notes..."
        t_start = time.time()

        # 1. Inline Audio STT
        t0 = time.time()
        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
        stt_resp = generate_fast([
            "Transcribe this English medical question from a patient. "
            "Output ONLY the spoken words. If unclear or silent, output NONE.",
            audio_part
        ])
        user_question = stt_resp.text.strip()
        print(f"[TIMING] STT took {time.time() - t0:.2f}s -> '{user_question}'")

        if not user_question or user_question.upper() == "NONE":
            display_text = "I didn't catch that clearly.\nPress SPACE to try again."
            time.sleep(2.0)
            return

        # 2. Emergency Triage Gate
        if check_emergency(user_question):
            state = "EMERGENCY"
            msg = "EMERGENCY DETECTED: Please call 1669 or seek urgent medical help immediately."
            display_text = msg
            speak_text(msg)
            time.sleep(4)
            return

        # 3. Vector Retrieval (clamped to available chunks for active_patient)
        t0 = time.time()
        col = get_collection()
        available_count = len(col.get(where={"patient_id": active_patient}).get("ids", []))
        if available_count == 0:
            display_text = f"No notes found for {active_patient}.\nPress B to switch profile."
            time.sleep(2.5)
            return

        safe_k = min(5, available_count)
        retrieved_docs = query_consultation(user_question, patient_id=active_patient, top_k=safe_k)
        print(f"[TIMING] ChromaDB search took {time.time() - t0:.2f}s ({len(retrieved_docs)} chunks)")
        context_block = "\n---\n".join(retrieved_docs)

        # 4. Grounded RAG Answer
        t0 = time.time()
        system_instruction = (
            "You are a helpful medical visit assistant. Answer the question using ONLY "
            "the facts stated in the provided consultation transcript OR the doctor's written notes. "
            "Do NOT pull outside medical facts from the internet or your training data. "
            "Keep the answer warm, clear, and under 2 short sentences. "
            "If the information is NOT mentioned in either the transcript or the doctor's notes, reply with these exact words: "
            "'That was not mentioned during your visit or in the doctor's notes. Please call the clinic to ask.'"
        )
        rag_prompt = f"CONSULTATION EXCERPTS:\n{context_block}\n\nPATIENT QUESTION: {user_question}"
        rag_resp = generate_fast([rag_prompt], system_instruction=system_instruction)
        answer = rag_resp.text.strip()
        print(f"[TIMING] RAG answer took {time.time() - t0:.2f}s")

        # 5. Display & Speak
        display_text = answer
        speak_text(answer)
        print(f"[TIMING] Total pipeline: {time.time() - t_start:.2f}s")

    except Exception as e:
        print("FULL ERROR:", repr(e))
        display_text = f"Error: {str(e)[:80]}"
        time.sleep(3)
    finally:
        state = "IDLE"
        display_text = "Press SPACE to ask a question."

def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split(" ")
        current_line = []
        for word in words:
            test_line = " ".join(current_line + [word])
            if font.size(test_line)[0] <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                current_line = [word]
        if current_line:
            lines.append(" ".join(current_line))
    return lines

def run_ui():
    global active_patient, stop_recording_flag
    pygame.init()

    # Position on the right half of the screen so PowerShell debug logs stay visible on the left
    info = pygame.display.Info()
    width = info.current_w // 2
    height = int(info.current_h * 0.88)
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{info.current_w - width},35"

    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
    pygame.display.set_caption("Medical Visit Assistant")

    font_large = pygame.font.SysFont(None, 32, bold=True)
    font_status = pygame.font.SysFont(None, 24, bold=True)
    font_footer = pygame.font.SysFont(None, 16)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                width, height = event.w, event.h
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_e:
                    running = False
                elif event.key == pygame.K_b and state == "IDLE":
                    active_patient = "patient_backup" if active_patient == "patient_live" else "patient_live"
                elif event.key in (pygame.K_SPACE, pygame.K_PAGEDOWN, pygame.K_RETURN):
                    if state == "IDLE":
                        threading.Thread(target=process_voice_interaction, daemon=True).start()
                    elif state == "LISTENING":
                        stop_recording_flag = True

        if state == "EMERGENCY":
            bg_color = (165, 20, 20)
            accent_color = (255, 255, 255)
        elif state == "LISTENING":
            bg_color = (15, 65, 45)
            accent_color = (100, 255, 160)
        elif state == "SPEAKING":
            bg_color = (20, 45, 85)
            accent_color = (255, 230, 100)
        else:
            bg_color = (18, 24, 34)
            accent_color = (130, 200, 255)

        screen.fill(bg_color)

        status_surf = font_status.render(f"STATUS: {state}", True, accent_color)
        screen.blit(status_surf, (width // 2 - status_surf.get_width() // 2, 40))

        pulse = int(10 * np.sin(time.time() * 5)) if state in ("LISTENING", "SPEAKING") else 0
        pygame.draw.circle(screen, accent_color, (width // 2, height // 3), 45 + pulse, 6)

        lines = wrap_text(display_text, font_large, width - 80)
        y_offset = height // 2 + 10
        for line in lines:
            text_surf = font_large.render(line, True, (255, 255, 255))
            screen.blit(text_surf, (width // 2 - text_surf.get_width() // 2, y_offset))
            y_offset += 44

        badge_text = (
            f"Profile: {active_patient.upper()} (B to switch)  |  "
            f"DB: {STORAGE_MODE.upper()}  |  E to exit"
        )
        badge_surf = font_footer.render(badge_text, True, (140, 155, 175))
        screen.blit(badge_surf, (width // 2 - badge_surf.get_width() // 2, height - 35))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()

if __name__ == "__main__":
    run_ui()