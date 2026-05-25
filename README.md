# CosmoVoice: Local Siri-Style AI Voice Assistant 🌌🎙️

CosmoVoice is a real-time, two-way conversational AI voice assistant written in Python. It features a stunning, Siri-style glassmorphic web interface (using CSS keyframe animations) integrated directly into a **Gradio settings panel** and backed by **FastAPI WebSockets**. 

It works entirely locally by recording your speech, transcribing it using **OpenAI Whisper** (leveraging MacBook M2 GPU acceleration via PyTorch MPS), processing it with a local **Ollama LLM**, and synthesizing natural verbal responses using **Kokoro TTS** or Google's **gTTS** (which supports English and Nepali Devanagari script).

---

## 🌟 Core Features

1. **Voice-First Design:** No submit buttons required. It automatically captures, records, and transcribes when you speak and silence is detected.
2. **Double-Layer Barge-in Interruption:** If you interrupt the assistant while it is speaking or thinking, it instantly halts audio playback locally and cancels active LLM/TTS operations in the backend, transitioning back to capture your next instruction.
3. **M2 Mac Optimization:** Automatically detects Apple Silicon hardware and configures PyTorch to use **MPS (Metal Performance Shaders)**, yielding sub-second transcription speeds.
4. **Multilingual Script Matching:** Seamlessly detects whether you spoke English, Devanagari Nepali, or Romanized Nepali, replying in the corresponding script and vocal language.
5. **Gradio Control Panel:** An easy-to-use Gradio dashboard to change models, sensitivity thresholds, and speech engines on the fly.
6. **Detailed Processing Panel:** An accordion-style console that shows real-time VAD voice levels, system latencies, and WebSocket logs for easy debugging.

---

## 🛠️ Architecture & State Machine

```
              ┌────────────────────────────────────────────────────────┐
              │                        BROWSER                         │
              │                                                        │
              │  Capture Mic  ──(Raw PCM Float32 Websocket Chunks)──┐  │
              │  Audio Queue  ◀──(Base64 encoded audio playbacks)──┐│  │
              │  Visual Orb   ◀──(JSON state change: LISTENING..)─┐││  │
              └───────────────────────────────────────────────────┼┼┼──┘
                                                                  │││
                                                                  ▼▼▼
              ┌────────────────────────────────────────────────────────┐
              │                     FASTAPI BACKEND                    │
              │                                                        │
              │  1. VAD Detector (Energy RMS check, tracks silence)    │
              │  2. Whisper STT (Apple MPS / CUDA accelerated)        │
              │  3. local Ollama LLM (/api/chat, conversational)       │
              │  4. Kokoro / gTTS (Dual-layer speech synthesis)        │
              └────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start Guide (MacBook M2 / Apple Silicon)

Follow these steps to set up and run CosmoVoice on your MacBook M2.

### Step 1: Clone or Open the Project
Ensure all files are placed in your working folder:
```
AIAssistant/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── voice_assistant/
│   ├── __init__.py
│   ├── audio.py
│   ├── stt.py
│   ├── llm.py
│   ├── tts.py
│   ├── vad.py
│   └── state.py
└── static/
    ├── index.html
    ├── style.css
    └── app.js
```

### Step 2: Install and Launch Ollama
1. Download and install [Ollama for macOS](https://ollama.com/download).
2. Open your terminal and start Ollama:
   ```bash
   ollama serve
   ```
3. In a separate terminal, pull your preferred conversational model (we highly recommend `llama3.2` as it is fast, lightweight, and conversational):
   ```bash
   ollama pull llama3.2
   ```

### Step 3: Create a Python Virtual Environment
Open a terminal in the project root directory (`AIAssistant/`) and run:
```bash
# Create a virtual environment using Python 3
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate
```

### Step 4: Install Dependencies
Install all requirements inside the active environment:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> [!TIP]
> **Optional: Install Kokoro TTS**
> If you wish to use the ultra-high-fidelity local Kokoro English speech engine (which runs completely locally using ONNX), run:
> ```bash
> pip install kokoro soundfile
> ```
> *Note: If Kokoro is not installed or fails to initialize, the app will automatically and gracefully fall back to `gTTS`, which requires no setup.*

### Step 5: Configure the Environment
Create your active `.env` file from the provided template:
```bash
cp .env.example .env
```
Inside `.env`, you can customize:
- `OLLAMA_MODEL`: E.g., `llama3.2` (or `mistral` / `gemma2:2b`).
- `WHISPER_MODEL`: Default is `base`. (You can set it to `tiny` for even faster speeds on CPU).
- `VAD_THRESHOLD`: Adjust sensitivity. (Increase it if you are in a noisy room).
- `SILENCE_DURATION_MS`: Wait duration before starting transcription.

### Step 6: Start CosmoVoice!
Launch the application:
```bash
python app.py
```
After the server starts, open your browser and navigate to:
**[http://localhost:7860](http://localhost:7860)**

---

## 🎙️ Interactive Usage & Speech Testing

1. **Activate the Assistant:** Click the **Start Assistant** button to connect the WebSocket and grant microphone access.
2. **Listen Mode:** The orb will pulse a gentle, slow **cyan glow** indicating the system is idle and listening.
3. **Speak:** Speak naturally. You will notice the orb immediately transitions to an energetic **crimson red pulse**, indicating it is recording your voice.
4. **Silence Trigger:** Stop speaking for about 1 second (1000ms). The orb will automatically turn into a rotating **golden yellow ring** while Whisper transcribes your utterance.
5. **Thinking:** Once transcribed, the orb shifts to a **purple-blue swirl** while Ollama generates a response.
6. **Vocal Output:** The assistant speaks its answer, accompanied by a vibrating **green ring**.
7. **Barge-in (Interruption):** While the assistant is speaking, say anything loudly (or click "Clear/Stop"). The local audio playback halts **instantly**, the backend stops generating, and the system transitions back to **recording** your new words immediately.

---

## 🛠️ Configuration Customization Guide

You can easily configure the assistant using **either** the Gradio UI Dashboard at runtime **or** by editing your `.env` configuration file:

### 1. Changing the Ollama LLM Model
* **Via Gradio:** Edit the **Local Ollama Model Name** text field and click *Apply & Save Configurations*.
* **Via `.env`:** Change `OLLAMA_MODEL=llama3.2` to another pulled model name (e.g. `OLLAMA_MODEL=phi3` or `gemma2:2b`).

### 2. Tuning Speech Sensitivity (VAD Threshold)
* If the assistant cuts you off too early or starts recording static noise, adjust the **VAD Microphone Sensitivity Slider**.
  - **Lower Values (e.g. `0.008`):** High sensitivity. Good for quiet rooms or whispered speech.
  - **Higher Values (e.g. `0.025`):** Lower sensitivity. Recommended for noisy office environments to filter background noise.

### 3. Tuning the Silence Window
* Adjust the **Silence End-of-Speech Window Slider** (in milliseconds):
  - If you are a fast speaker, lower it (e.g., `800ms`) for extremely snappy, instant voice replies.
  - If you speak slowly and take natural pauses mid-sentence, increase it (e.g., `1500ms`) to avoid being cut off.

### 4. Changing Whisper STT Model Size
* Whisper supports `tiny`, `base`, `small`, `medium`, and `large`.
  - On M2 CPU, `tiny` (74M params) and `base` (144M params) run in sub-second speeds.
  - `small` (244M params) offers superior multilingual accuracy with a very minor increase in computation time.
