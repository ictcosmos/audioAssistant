import numpy as np
import logging

logger = logging.getLogger(__name__)

class VoiceActivityDetector:
    """
    Lightweight, energy-based Voice Activity Detector (VAD).
    Uses Root Mean Square (RMS) amplitude thresholding and a silence timer
    to detect when speech starts and when a speaker has finished.
    """
    def __init__(self, threshold: float = 0.015, silence_duration_ms: int = 1000):
        self.threshold = threshold
        self.silence_duration_ms = silence_duration_ms
        
        # VAD state tracking
        self.is_speaking = False
        self.silence_accumulator_ms = 0
        
    def reset(self):
        """Resets the detector's state."""
        self.is_speaking = False
        self.silence_accumulator_ms = 0
        logger.debug("VAD state reset.")

    def process_chunk(self, float32_chunk: np.ndarray, sample_rate: int = 16000) -> tuple[bool, bool, bool]:
        """
        Processes a raw audio chunk.
        
        Args:
            float32_chunk: numpy array of Float32 PCM samples.
            sample_rate: sample rate of the input audio (default 16000).
            
        Returns:
            A tuple of (is_speaking, speech_started, speech_ended):
            - is_speaking: True if active speech is currently detected or recording is in progress.
            - speech_started: True on the exact frame speech went from inactive -> active.
            - speech_ended: True on the exact frame silence duration exceeded the threshold,
                            indicating the user finished speaking.
        """
        if len(float32_chunk) == 0:
            return self.is_speaking, False, False

        # Calculate Root Mean Square (RMS) energy of the frame
        rms = np.sqrt(np.mean(float32_chunk ** 2))
        
        # Calculate duration of this chunk in milliseconds
        chunk_duration_ms = (len(float32_chunk) / sample_rate) * 1000
        
        speech_started = False
        speech_ended = False

        if rms >= self.threshold:
            # Voice activity detected
            self.silence_accumulator_ms = 0
            if not self.is_speaking:
                self.is_speaking = True
                speech_started = True
                logger.info(f"VAD: Speech started detected (RMS: {rms:.4f} > Threshold: {self.threshold:.4f})")
        else:
            # Silence detected in this chunk
            if self.is_speaking:
                self.silence_accumulator_ms += chunk_duration_ms
                if self.silence_accumulator_ms >= self.silence_duration_ms:
                    self.is_speaking = False
                    speech_ended = True
                    self.silence_accumulator_ms = 0
                    logger.info(f"VAD: Speech end detected (Silence duration: {self.silence_duration_ms}ms reached)")
                    
        return self.is_speaking, speech_started, speech_ended
