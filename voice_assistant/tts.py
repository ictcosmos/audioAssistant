import os
import re
import logging
from gtts import gTTS
from voice_assistant.audio import get_temp_path

logger = logging.getLogger(__name__)

# Try to import kokoro for high-fidelity local English TTS
KOKORO_AVAILABLE = False
kokoro_model = None

try:
    # Kokoro is a lightweight 82M param model that uses soundfile & ONNX
    import kokoro
    import soundfile as sf
    KOKORO_AVAILABLE = True
    logger.info("Kokoro library imported successfully.")
except ImportError:
    logger.info("Kokoro TTS library not found. Falling back to gTTS for English.")

def is_devanagari(text: str) -> bool:
    """Checks if the text contains Devanagari characters (used in written Nepali)."""
    return bool(re.search(r'[\u0900-\u097f]', text))

class SpeechSynthesizer:
    """
    Manages TTS synthesis with language routing and fallback policies.
    Routes:
    - Devanagari text -> gTTS Nepali.
    - Latin/Roman text -> Kokoro English (if available), otherwise gTTS English.
    """
    def __init__(self, use_kokoro_if_available: bool = True):
        self.use_kokoro = use_kokoro_if_available
        self.kokoro_initialized = False
        self.voice = None
        
    def _init_kokoro(self) -> bool:
        """Initializes the Kokoro ONNX model weights and voice profiles."""
        global kokoro_model
        if not KOKORO_AVAILABLE or not self.use_kokoro:
            return False
            
        try:
            logger.info("Initializing Kokoro TTS model (downloading weights if not cached)...")
            # kokoro.Kokoro() downloads kokoro-v0.19.onnx and voices.bin if not present
            self.voice = kokoro.Kokoro("voices.bin")
            self.kokoro_initialized = True
            logger.info("Kokoro TTS successfully initialized.")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize Kokoro TTS: {e}. Falling back to gTTS.")
            self.kokoro_initialized = False
            return False

    def synthesize_speech(self, text: str, language_hint: str = "auto") -> str:
        """
        Synthesizes the text into speech.
        
        Args:
            text: The transcript to speak.
            language_hint: Optional hint ('en', 'ne', 'roman_ne', 'auto').
            
        Returns:
            Absolute filepath to the synthesized MP3 or WAV file.
        """
        # Clean text from visual formatting (like asterisks or bold markings)
        text = re.sub(r'[*_`#\-\[\]]', '', text)
        text = text.replace("\n", " ").strip()
        
        if not text:
            logger.warning("TTS received empty text.")
            return ""

        # Determine language/script
        if language_hint == "ne" or (language_hint == "auto" and is_devanagari(text)):
            # Direct to Nepali Devanagari gTTS
            logger.info("TTS: Routing to gTTS (Nepali Devanagari)")
            return self._synthesize_gtts(text, lang="ne")
        
        elif language_hint == "roman_ne":
            # Romanized Nepali (Latin script). Using gTTS English or Nepali fallback.
            # gTTS 'ne' only works on Devanagari. So Roman Nepali sounds best in gTTS 'en' (read phonetically) 
            # or standard English.
            logger.info("TTS: Routing Roman Nepali to gTTS (English / Romanized phonetic)")
            return self._synthesize_gtts(text, lang="en")
            
        else:
            # English or standard fallback
            if self.use_kokoro and KOKORO_AVAILABLE:
                if not self.kokoro_initialized:
                    self._init_kokoro()
                    
                if self.kokoro_initialized and self.voice:
                    try:
                        logger.info("TTS: Routing to local Kokoro (English)")
                        # Synthesize using Kokoro. Default voice 'af_bella' (or any available like 'af_heart')
                        # Generates audio as a numpy array, rate is 24000Hz
                        audio, out_text = self.voice.generate(text, voice="af_bella", speed=1.0)
                        
                        if audio is not None and len(audio) > 0:
                            filepath = get_temp_path(extension="wav", prefix="assistant_")
                            import soundfile as sf
                            sf.write(filepath, audio, 24000)
                            logger.info(f"TTS: Kokoro saved speech to {filepath}")
                            return filepath
                        else:
                            logger.warning("Kokoro returned empty audio array. Falling back to gTTS.")
                    except Exception as ke:
                        logger.error(f"Error during Kokoro synthesis: {ke}. Falling back to gTTS.")
                        
            # Fallback to gTTS English
            logger.info("TTS: Routing to gTTS (English)")
            return self._synthesize_gtts(text, lang="en")

    def _synthesize_gtts(self, text: str, lang: str) -> str:
        """Helper to synthesize audio using gTTS."""
        try:
            filepath = get_temp_path(extension="mp3", prefix="assistant_")
            tts = gTTS(text=text, lang=lang, slow=False)
            tts.save(filepath)
            logger.info(f"TTS: gTTS ({lang}) saved speech to {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"gTTS synthesis failed: {e}", exc_info=True)
            # Critical fallback: return empty or try english if ne failed
            if lang == "ne":
                logger.warning("Nepali gTTS failed. Retrying with English gTTS fallback...")
                return self._synthesize_gtts(text, lang="en")
            return ""
