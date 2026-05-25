import os
import asyncio
import logging
import numpy as np
import gradio as gr
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Import our custom modules
from voice_assistant.state import AssistantState, SessionManager
from voice_assistant.audio import save_wav, clean_temp_files, TEMP_DIR
from voice_assistant.vad import VoiceActivityDetector
from voice_assistant.stt import SpeechToTextManager
from voice_assistant.llm import OllamaClient
from voice_assistant.tts import SpeechSynthesizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("main_app")

# Load environment configuration
load_dotenv()

# System Config Variables (Default values synced from .env)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
VAD_THRESHOLD = float(os.getenv("VAD_THRESHOLD", "0.015"))
SILENCE_DURATION_MS = int(os.getenv("SILENCE_DURATION_MS", "1000"))

# Initialize Core System Engines
session = SessionManager()
whisper_stt = SpeechToTextManager(model_name=WHISPER_MODEL)
ollama_client = OllamaClient(host=OLLAMA_HOST, model_name=OLLAMA_MODEL)
tts_synthesizer = SpeechSynthesizer(use_kokoro_if_available=True)

# Create FastAPI app
app = FastAPI(title="CosmoVoice FastAPI Backend")

# Ensure temporary audio directory is mounted to serve generated speech files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/temp_audio", StaticFiles(directory=TEMP_DIR), name="temp_audio")

@app.get("/voice-assistant")
async def get_ui():
    """Serves the premium Siri-orb client interface."""
    index_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    return FileResponse(index_path)

# Cleanup temporary audio files on startup to keep directory clean
clean_temp_files()


async def run_voice_pipeline(websocket: WebSocket, audio_buffer: list):
    """
    Executes the conversational pipeline asynchronously:
    1. Concatenates PCM buffer & saves WAV.
    2. Transcribes WAV using Whisper STT (threaded).
    3. Triggers Local Ollama LLM response streaming.
    4. Synthesizes Ollama response into speech using Kokoro/gTTS (threaded).
    5. Streams the audio file URL to the client.
    """
    wav_path = None
    try:
        # Step 1: Save wav file
        logger.info("Voice Pipeline: Concatenating and saving audio buffer...")
        pcm_data = np.concatenate(audio_buffer)
        
        # Guard: Ensure we actually recorded some audio
        if len(pcm_data) < 2000:
            logger.warning("Voice Pipeline: Recorded audio is too short. Aborting.")
            await session.set_state(AssistantState.LISTENING)
            await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
            return
            
        wav_path = save_wav(pcm_data)
        
        # Step 2: Whisper Transcription
        logger.info("Voice Pipeline: Running Whisper STT transcription...")
        await session.set_state(AssistantState.TRANSCRIBING)
        await websocket.send_json({"type": "STATE_CHANGE", "state": "TRANSCRIBING"})
        await websocket.send_json({"type": "LOG", "message": "Transcribing audio chunk...", "level": "info"})
        
        # Run CPU/GPU heavy Whisper model in a background thread to prevent blocking FastAPI event loop
        transcription_text = await asyncio.to_thread(whisper_stt.transcribe, wav_path)
        
        # Clean up temp user recording file immediately
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
            wav_path = None
            
        # Empty text guard
        if not transcription_text:
            logger.info("Voice Pipeline: No transcription yielded. Returning to listening.")
            await session.set_state(AssistantState.LISTENING)
            await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
            await websocket.send_json({"type": "USER_TRANSCRIPT", "text": "[Silence]"})
            await websocket.send_json({"type": "LOG", "message": "VAD triggered, but Whisper detected no speech.", "level": "warning"})
            return

        # Send text transcript to client
        await websocket.send_json({"type": "USER_TRANSCRIPT", "text": transcription_text})
        session.add_user_message(transcription_text)
        
        # Step 3: Ollama Reasoning
        logger.info("Voice Pipeline: Querying local Ollama model...")
        await session.set_state(AssistantState.THINKING)
        await websocket.send_json({"type": "STATE_CHANGE", "state": "THINKING"})
        await websocket.send_json({"type": "LOG", "message": "Ollama is thinking...", "level": "info"})
        await websocket.send_json({"type": "ASSISTANT_REPLY", "text": "..."})

        full_reply = ""
        # Stream Ollama output and push chunks to visual subtitle in real-time
        async for text_chunk in ollama_client.stream_chat(session.get_history()):
            # Check for cancellation (e.g. if task was cancelled via asyncio)
            # Under asyncio.CancelledError, it will abort. We handle this in task try/except
            full_reply += text_chunk
            await websocket.send_json({"type": "ASSISTANT_REPLY", "text": full_reply})
            
        # Strip final answer and add to history
        full_reply = full_reply.strip()
        if not full_reply:
            full_reply = "I'm sorry, I couldn't formulate a response."
            await websocket.send_json({"type": "ASSISTANT_REPLY", "text": full_reply})
            
        session.add_assistant_message(full_reply)
        logger.info(f"Voice Pipeline: Ollama generated reply: '{full_reply}'")

        # Step 4: TTS Synthesis
        logger.info("Voice Pipeline: Synthesizing speech...")
        await session.set_state(AssistantState.SPEAKING)
        await websocket.send_json({"type": "STATE_CHANGE", "state": "SPEAKING"})
        await websocket.send_json({"type": "LOG", "message": "Synthesizing vocal response...", "level": "info"})

        # Run TTS inside a thread pool (blocking gTTS/Kokoro operations)
        speech_file = await asyncio.to_thread(tts_synthesizer.synthesize_speech, full_reply)
        
        if speech_file and os.path.exists(speech_file):
            filename = os.path.basename(speech_file)
            # URL accessible by browser static mounting
            audio_url = f"/temp_audio/{filename}"
            
            # Step 5: Send playback instruction to client
            await websocket.send_json({
                "type": "AUDIO_PLAY",
                "url": audio_url,
                "text": full_reply
            })
            await websocket.send_json({"type": "LOG", "message": "Streaming voice output to client.", "level": "success"})
        else:
            logger.error("Voice Pipeline: TTS speech synthesis failed.")
            await session.set_state(AssistantState.LISTENING)
            await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
            await websocket.send_json({"type": "LOG", "message": "Vocal synthesis failed. Resetting.", "level": "error"})
            
    except asyncio.CancelledError:
        logger.warning("Voice Pipeline: Pipeline execution cancelled due to user interruption!")
        # Perform cleanups
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except:
                pass
        await websocket.send_json({"type": "LOG", "message": "Speech generation cancelled. User interrupted.", "level": "warning"})
        # We don't change state here since the interruption websocket handler handles transition
    except Exception as e:
        logger.error(f"Voice Pipeline: Error in pipeline execution: {e}", exc_info=True)
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except:
                pass
        await session.set_state(AssistantState.LISTENING)
        await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
        await websocket.send_json({"type": "LOG", "message": f"Error: {str(e)}", "level": "error"})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    Low-latency full-duplex WebSocket router.
    Streams raw microphone bytes into VAD, and registers cancellation handlers.
    """
    await websocket.accept()
    logger.info("WS: Client connected via WebSocket.")
    
    # 1. Sync VAD sensitivity parameters with the browser client
    await websocket.send_json({
        "type": "CONFIG",
        "vad_threshold": VAD_THRESHOLD
    })
    
    # Initialize session state
    await session.set_state(AssistantState.LISTENING)
    await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
    
    # Instantiates a fresh session-specific VAD detector
    vad_detector = VoiceActivityDetector(threshold=VAD_THRESHOLD, silence_duration_ms=SILENCE_DURATION_MS)
    audio_buffer = []
    
    try:
        while True:
            # We receive either text (control messages) or binary (raw audio PCM Float32 chunks)
            message = await websocket.receive()
            
            if "bytes" in message:
                # Binary audio packet received
                binary_bytes = message["bytes"]
                
                # Check backend state
                curr_state = session.state
                
                # We only process/record audio in LISTENING or RECORDING states
                if curr_state in [AssistantState.LISTENING, AssistantState.RECORDING]:
                    # Extract Float32 array
                    pcm_chunk = np.frombuffer(binary_bytes, dtype=np.float32)
                    
                    is_speaking, speech_started, speech_ended = vad_detector.process_chunk(pcm_chunk)
                    
                    if speech_started:
                        # User began speaking! Update state and prepare recording buffer
                        logger.info("WS: VAD Speech start caught. Swapping state to RECORDING.")
                        await session.set_state(AssistantState.RECORDING)
                        await websocket.send_json({"type": "STATE_CHANGE", "state": "RECORDING"})
                        await websocket.send_json({"type": "LOG", "message": "Voice detected. Recording...", "level": "info"})
                        audio_buffer = [pcm_chunk]
                        
                    elif curr_state == AssistantState.RECORDING:
                        # Append raw PCM chunk to buffer
                        audio_buffer.append(pcm_chunk)
                        
                        if speech_ended:
                            # User stopped speaking! Transition to processing
                            logger.info(f"WS: VAD Silence threshold reached. Triggering Whisper & Ollama pipeline.")
                            await session.set_state(AssistantState.TRANSCRIBING)
                            await websocket.send_json({"type": "STATE_CHANGE", "state": "TRANSCRIBING"})
                            
                            # Create an async task for the generation pipeline and register it for cancellation
                            pipeline_task = asyncio.create_task(run_voice_pipeline(websocket, audio_buffer))
                            session.register_task(pipeline_task)
                            audio_buffer = []
                            vad_detector.reset()
                            
            elif "text" in message:
                # Control signal JSON
                data = json_data = {}
                try:
                    import json
                    data = json.loads(message["text"])
                except Exception as je:
                    logger.error(f"WS: Failed to decode text control JSON: {je}")
                    continue
                    
                msg_type = data.get("type")
                logger.info(f"WS: Control message received: '{msg_type}'")
                
                if msg_type == "START":
                    logger.info("WS: Initializing voice active listening...")
                    await session.set_state(AssistantState.LISTENING)
                    await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
                    vad_detector.reset()
                    
                elif msg_type == "STOP":
                    logger.info("WS: Stopping voice listening...")
                    # Cancel any active generation
                    await session.interrupt_active_task()
                    await session.set_state(AssistantState.IDLE)
                    await websocket.send_json({"type": "STATE_CHANGE", "state": "IDLE"})
                    await websocket.send_json({"type": "STOP_AUDIO"})
                    audio_buffer = []
                    
                elif msg_type == "INTERRUPT":
                    # BARGE-IN TRIGGERED!
                    logger.warning("WS: BARGE-IN INTERRUPT trigger received from client.")
                    # 1. Instantly stop the active LLM + TTS pipeline
                    cancelled = await session.interrupt_active_task()
                    # 2. Tell client to instantly mute active playback (redundant safety check)
                    await websocket.send_json({"type": "STOP_AUDIO"})
                    
                    # 3. Swap state straight back to RECORDING to capture the new utterance
                    await session.set_state(AssistantState.RECORDING)
                    await websocket.send_json({"type": "STATE_CHANGE", "state": "RECORDING"})
                    await websocket.send_json({"type": "LOG", "message": "Barge-in! Assistant stopped. Listening to you...", "level": "warning"})
                    
                    # Clear buffers and prepare fresh VAD state
                    audio_buffer = []
                    vad_detector.reset()
                    vad_detector.is_speaking = True # Force recording state
                    
                elif msg_type == "PLAYBACK_FINISHED":
                    # Assistant completed speaking all files. Swap back to listening mode
                    if session.state == AssistantState.SPEAKING:
                        logger.info("WS: Client completed vocal playback. Returning to LISTENING state.")
                        await session.set_state(AssistantState.LISTENING)
                        await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
                        vad_detector.reset()
                        
                elif msg_type == "CLEAR":
                    logger.info("WS: Clearing conversation session history.")
                    await session.interrupt_active_task()
                    await websocket.send_json({"type": "STOP_AUDIO"})
                    session.clear_history()
                    await session.set_state(AssistantState.LISTENING)
                    await websocket.send_json({"type": "STATE_CHANGE", "state": "LISTENING"})
                    await websocket.send_json({"type": "LOG", "message": "Conversation history cleared.", "level": "info"})
                    audio_buffer = []
                    vad_detector.reset()
                    
    except WebSocketDisconnect:
        logger.info("WS: WebSocket client disconnected.")
    except Exception as e:
        logger.error(f"WS: Error inside WebSocket loop: {e}", exc_info=True)
    finally:
        # Cancel any orphan generation tasks
        await session.interrupt_active_task()
        await session.set_state(AssistantState.IDLE)


# ==========================================================================
# Gradio Control Dashboard Configuration
# ==========================================================================

# Synchronize Gradio settings with backend parameters in real-time
def apply_settings(whisper_size, ollama_model, threshold, silence_ms, tts_engine):
    global WHISPER_MODEL, OLLAMA_MODEL, VAD_THRESHOLD, SILENCE_DURATION_MS, whisper_stt, ollama_client, tts_synthesizer
    
    messages = []
    
    # 1. Update Whisper Model
    if whisper_size != WHISPER_MODEL:
        logger.info(f"Gradio: Updating Whisper model size: {WHISPER_MODEL} -> {whisper_size}")
        WHISPER_MODEL = whisper_size
        # Force re-initialization of STT
        whisper_stt = SpeechToTextManager(model_name=WHISPER_MODEL)
        messages.append(f"Whisper updated to '{whisper_size}'.")
        
    # 2. Update Ollama Model
    if ollama_model != OLLAMA_MODEL:
        logger.info(f"Gradio: Updating Ollama model name: {OLLAMA_MODEL} -> {ollama_model}")
        OLLAMA_MODEL = ollama_model
        ollama_client = OllamaClient(host=OLLAMA_HOST, model_name=OLLAMA_MODEL)
        messages.append(f"Ollama model updated to '{ollama_model}'.")
        
    # 3. Update VAD Parameters
    VAD_THRESHOLD = float(threshold)
    SILENCE_DURATION_MS = int(silence_ms)
    messages.append(f"VAD threshold: {VAD_THRESHOLD:.4f}, silence window: {SILENCE_DURATION_MS}ms synced.")
    
    # 4. Update TTS Engine Options
    use_kokoro = (tts_engine == "Kokoro (high-fidelity English, fallback gTTS)")
    tts_synthesizer = SpeechSynthesizer(use_kokoro_if_available=use_kokoro)
    messages.append(f"TTS engine: {'Kokoro + gTTS' if use_kokoro else 'gTTS only'} active.")
    
    clean_temp_files()
    
    summary = " | ".join(messages)
    logger.info(f"Gradio Settings Applied: {summary}")
    return f"⚡ Settings Saved: {summary}"

# Gradio Page Design
with gr.Blocks(title="CosmoVoice Control Panel", css="footer {visibility: hidden}") as demo:
    gr.Markdown(
        """
        # CosmoVoice Core Dashboard
        **Configure local model engines, analyze sensitivity, and converse in real-time.**
        """
    )
    
    with gr.Row():
        # Configuration Column (Gradio UI elements)
        with gr.Column(scale=4):
            gr.Markdown("### Engine Configurations")
            
            opt_whisper = gr.Dropdown(
                choices=["tiny", "base", "small", "medium", "large"],
                value=WHISPER_MODEL,
                label="Whisper Speech-to-Text Model Size",
                info="M2 Mac: 'tiny' or 'base' are sub-second speed; 'small' is very accurate."
            )
            
            opt_ollama = gr.Textbox(
                value=OLLAMA_MODEL,
                label="Local Ollama Model Name",
                placeholder="e.g. llama3.2, mistral, gemma2:2b",
                info="Ensure the selected model is running in your terminal via `ollama run <model>`."
            )
            
            opt_tts = gr.Dropdown(
                choices=["Kokoro (high-fidelity English, fallback gTTS)", "gTTS only (fast, lightweight Google TTS)"],
                value="Kokoro (high-fidelity English, fallback gTTS)",
                label="TTS Engine",
                info="gTTS is used for Nepali speech synthesis natively."
            )
            
            gr.Markdown("### Voice Activity Calibration")
            
            opt_threshold = gr.Slider(
                minimum=0.005,
                maximum=0.05,
                step=0.001,
                value=VAD_THRESHOLD,
                label="VAD Microphone Sensitivity (Threshold)",
                info="Lower is more sensitive (detects quiet whispering). Recommended: 0.015."
            )
            
            opt_silence = gr.Slider(
                minimum=500,
                maximum=2500,
                step=100,
                value=SILENCE_DURATION_MS,
                label="Silence End-of-Speech Window (ms)",
                info="Time to wait after you stop speaking before assistant replies. Recommended: 800 - 1200 ms."
            )
            
            btn_apply = gr.Button("Apply & Save Configurations", variant="primary")
            status_txt = gr.Markdown("*Adjust options and click save to apply configurations.*")
            
        # Visual Interactive Sub-frame Column (Siri Orb inside iframe)
        with gr.Column(scale=7):
            gr.Markdown("### Live Assistant Interface")
            # We embed our custom clean HTML visualizer inside an isolated iframe,
            # which connects back to the mounted FastAPI socket /ws.
            # This isolates visual styling while allowing full access to browser mics.
            gr.HTML(
                """
                <iframe src="/voice-assistant" 
                        allow="microphone" 
                        style="width: 100%; height: 680px; border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; box-shadow: 0 8px 32px rgba(0,0,0,0.3);">
                </iframe>
                """
            )
            
    # Trigger setting updates
    btn_apply.click(
        fn=apply_settings,
        inputs=[opt_whisper, opt_ollama, opt_threshold, opt_silence, opt_tts],
        outputs=status_txt
    )

# Mount Gradio sub-app on FastAPI server root
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    # Clean temp folder and launch server on configurable port
    clean_temp_files()
    port = int(os.getenv("PORT", "7860"))
    logger.info(f"Starting server on http://localhost:{port}")
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
