import asyncio
from enum import Enum
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class AssistantState(Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"

class SessionManager:
    """
    Manages the conversational memory, current playback tasks, and states.
    Allows async pipeline cancellation upon interruption.
    """
    def __init__(self):
        self._state: AssistantState = AssistantState.IDLE
        self._history: List[Dict[str, str]] = []
        self._active_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        
        # Max conversation turns to keep in memory (sliding window)
        self.max_history_turns = 10
        
        # Default system prompt for a natural voice assistant
        self.system_prompt = (
            "You are a friendly, natural, and helpful local voice assistant. "
            "Your replies must be very concise (1-3 sentences maximum) and suitable for being spoken aloud. "
            "DO NOT use markdown, bullet points, asterisks, bolding, numbered lists, or code formatting. "
            "Spell out abbreviations or symbols so they sound natural when spoken. "
            "Reply in the exact same language or script style as the user: "
            "if they speak English, reply in English; if they speak Nepali (Devanagari), reply in Nepali Devanagari; "
            "if they speak Roman Nepali, reply in Romanized Nepali. "
            "Be conversational, warm, and highly responsive."
        )
        self.clear_history()

    @property
    def state(self) -> AssistantState:
        return self._state

    async def set_state(self, new_state: AssistantState) -> None:
        async with self._lock:
            if self._state != new_state:
                logger.info(f"State transition: {self._state.name} -> {new_state.name}")
                self._state = new_state

    def clear_history(self) -> None:
        """Resets the history and includes the system prompt."""
        self._history = [{"role": "system", "content": self.system_prompt}]
        logger.info("Conversation history cleared.")

    def get_history(self) -> List[Dict[str, str]]:
        return self._history

    def add_user_message(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})
        self._trim_history()

    def add_assistant_message(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text})
        self._trim_history()

    def _trim_history(self) -> None:
        """Keeps the system prompt, but slides the rest of the history."""
        # System prompt is index 0. User and Assistant are index 1 onwards.
        # Each turn is 2 messages (user + assistant). So 10 turns = 20 messages.
        non_system_messages = self._history[1:]
        max_messages = self.max_history_turns * 2
        
        if len(non_system_messages) > max_messages:
            trimmed = non_system_messages[-max_messages:]
            self._history = [self._history[0]] + trimmed
            logger.debug(f"Trimmed history to last {self.max_history_turns} turns.")

    def register_task(self, task: asyncio.Task) -> None:
        """Registers the currently executing generation pipeline task."""
        self._active_task = task

    def clear_task(self) -> None:
        """Clears the registered generation task when it completes."""
        self._active_task = None

    async def interrupt_active_task(self) -> bool:
        """
        Cancels the active LLM or TTS generation task if running.
        Returns True if a task was actively cancelled, False otherwise.
        """
        if self._active_task and not self._active_task.done():
            logger.warning("Interrupting active generation task!")
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                logger.info("Active generation task successfully cancelled.")
            self._active_task = None
            return True
        return False
