import httpx
import json
import logging
from typing import AsyncGenerator, List, Dict

logger = logging.getLogger(__name__)

class OllamaClient:
    """
    Asynchronous client for interacting with the local Ollama LLM service.
    Queries /api/tags to verify models and /api/chat to generate conversational responses.
    """
    def __init__(self, host: str = "http://localhost:11434", model_name: str = "llama3.2"):
        self.host = host.rstrip("/")
        self.model_name = model_name

    async def verify_ollama_and_model(self) -> tuple[bool, str]:
        """
        Queries Ollama status and checks if the configured model is installed.
        Returns (success_boolean, status_message).
        """
        url = f"{self.host}/api/tags"
        logger.info(f"LLM: Checking Ollama status at {url}...")
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(url)
                
            if response.status_code != 200:
                return False, f"Ollama returned status code {response.status_code}."
                
            data = response.json()
            models = [m.get("name") for m in data.get("models", [])]
            # Ollama models can have ':latest' or tag names, check prefix/exact match
            matching_model = None
            for m in models:
                if m == self.model_name or m.split(":")[0] == self.model_name:
                    matching_model = m
                    break
                    
            if not matching_model:
                available_models = ", ".join(models) if models else "none"
                return False, (
                    f"Model '{self.model_name}' not found. "
                    f"Please run `ollama pull {self.model_name}`. "
                    f"Available local models: {available_models}"
                )
            
            logger.info(f"LLM: Ollama is running and model '{matching_model}' is available.")
            return True, f"Ollama is active with model '{matching_model}'."
            
        except httpx.ConnectError:
            logger.error("LLM: Ollama connection failed. Is it running?")
            return False, "Ollama is not running. Please start Ollama (e.g. `ollama serve`)."
        except Exception as e:
            logger.error(f"LLM: Unexpected error verifying Ollama: {e}")
            return False, f"Ollama connection error: {str(e)}"

    async def stream_chat(self, messages: List[Dict[str, str]]) -> AsyncGenerator[str, None]:
        """
        Streams response chunks from Ollama /api/chat.
        Restricts tokens/length and sets reasonable parameters for fast, voice-friendly replies.
        """
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0.7,
                "num_predict": 120,   # Keep responses relatively brief for conversational speech
                "top_p": 0.9,
            }
        }
        
        logger.info(f"LLM: Sending prompt to {self.model_name}. System prompt + {len(messages)-1} messages.")
        
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        yield f"Error: Ollama returned status code {response.status_code}."
                        return

                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                            content = chunk.get("message", {}).get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            logger.error(f"LLM: Failed to parse streaming JSON chunk: {line}")
                            
        except httpx.HTTPError as he:
            logger.error(f"LLM: HTTP connection error while streaming chat: {he}")
            yield "Sorry, I had trouble connecting to my local brain. Please verify Ollama is active."
        except Exception as e:
            logger.error(f"LLM: Unexpected error in Ollama streaming: {e}", exc_info=True)
            yield "Sorry, an unexpected error occurred while thinking."
