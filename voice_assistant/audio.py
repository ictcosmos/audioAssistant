import os
import uuid
import numpy as np
import scipy.io.wavfile as wavfile
import logging

logger = logging.getLogger(__name__)

TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)

def convert_float32_to_int16(float32_data: np.ndarray) -> np.ndarray:
    """Converts Float32 PCM (-1.0 to 1.0) to Int16 PCM (-32768 to 32767)"""
    # Clip values to prevent overflow wrap-around
    clipped = np.clip(float32_data, -1.0, 1.0)
    int16_data = (clipped * 32767.0).astype(np.int16)
    return int16_data

def save_wav(audio_data: np.ndarray, sample_rate: int = 16000) -> str:
    """
    Saves a numpy array of PCM data (either float32 or int16) to a temporary WAV file.
    Returns the absolute path to the generated file.
    """
    filename = f"user_{uuid.uuid4().hex}.wav"
    filepath = os.path.join(TEMP_DIR, filename)
    
    # Ensure data is in standard Int16 format for maximum compatibility
    if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
        pcm_data = convert_float32_to_int16(audio_data)
    else:
        pcm_data = audio_data.astype(np.int16)
        
    wavfile.write(filepath, sample_rate, pcm_data)
    logger.debug(f"Saved audio file to {filepath} (size: {len(pcm_data)} samples)")
    return filepath

def clean_temp_files():
    """Cleans up all temporary audio files in the temp directory."""
    try:
        count = 0
        for f in os.listdir(TEMP_DIR):
            file_path = os.path.join(TEMP_DIR, f)
            if os.path.isfile(file_path) and (f.startswith("user_") or f.startswith("assistant_")):
                os.remove(file_path)
                count += 1
        if count > 0:
            logger.info(f"Cleaned up {count} temporary audio files.")
    except Exception as e:
        logger.error(f"Error cleaning temporary audio files: {e}")

def get_temp_path(extension: str = "mp3", prefix: str = "assistant_") -> str:
    """Generates a safe path for an assistant TTS output file."""
    filename = f"{prefix}{uuid.uuid4().hex}.{extension}"
    return os.path.join(TEMP_DIR, filename)
