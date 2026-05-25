import os
import threading
import logging

logger = logging.getLogger(__name__)

class SpeechToTextManager:
    """
    Manages loading and transcribing using the OpenAI Whisper model.
    Utilizes PyTorch with MPS (Metal Performance Shaders) on M2 Mac for fast inference.
    """
    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        
    def _get_device(self) -> str:
        """Determines the best available device for PyTorch (MPS, CUDA, or CPU)."""
        import torch
        if torch.backends.mps.is_available():
            logger.info("Apple Silicon GPU (MPS) detected for Whisper.")
            return "mps"
        elif torch.cuda.is_available():
            logger.info("NVIDIA CUDA GPU detected for Whisper.")
            return "cuda"
        else:
            logger.info("Whisper falling back to CPU.")
            return "cpu"

    def load_model(self):
        """Lazily loads the Whisper model in a thread-safe manner."""
        import whisper
        with self._lock:
            if self._model is None:
                device = self._get_device()
                logger.info(f"Loading Whisper '{self.model_name}' model on device: {device}...")
                
                # Note: PyTorch MPS on Mac sometimes has compatibility issues with specific FP16 operations.
                # Standard practice is to use FP32 on CPU/MPS for stability unless explicitly cuda.
                self._model = whisper.load_model(self.model_name, device=device)
                logger.info(f"Whisper model '{self.model_name}' successfully loaded.")

    def transcribe(self, audio_path: str) -> str:
        """
        Transcribes the given WAV audio file.
        Automatically detects language (English, Nepali, Roman Nepali).
        """
        if self._model is None:
            self.load_model()
            
        with self._lock:
            if not os.path.exists(audio_path):
                logger.error(f"STT: Audio file not found at {audio_path}")
                return ""
            
            logger.info(f"STT: Starting transcription of {audio_path}...")
            
            # Use FP16 only if running on CUDA. MPS/CPU runs best on FP32.
            device = str(self._model.device)
            fp16 = (device == "cuda")
            
            try:
                # Transcribe with language auto-detection
                result = self._model.transcribe(audio_path, fp16=fp16)
                text = result.get("text", "").strip()
                detected_lang = result.get("language", "unknown")
                logger.info(f"STT: Successfully transcribed. Detected language: '{detected_lang}'. Text: '{text}'")
                return text
            except Exception as e:
                logger.error(f"STT: Error during transcription: {e}", exc_info=True)
                return ""
