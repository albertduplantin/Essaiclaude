"""
Local LLM Provider implementation (for Ollama, LM Studio, etc.)
"""

from typing import List, Optional, AsyncIterator
import httpx

from rag_agent.abstractions.llm_provider import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse
)
from rag_agent.utils.exceptions import LLMError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class LocalModelProvider(BaseLLMProvider):
    """
    Local model provider for self-hosted LLMs

    Supports:
    - Ollama
    - LM Studio
    - Text Generation Inference
    - vLLM
    - Any OpenAI-compatible API
    """

    def __init__(
        self,
        model_name: str = "llama2",
        base_url: str = "http://localhost:11434",
        api_type: str = "ollama",  # ollama, openai-compatible
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ):
        """
        Initialize local model provider

        Args:
            model_name: Model name
            base_url: Base URL of the local server
            api_type: Type of API (ollama, openai-compatible)
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            **kwargs: Additional parameters
        """
        super().__init__(model_name, temperature, max_tokens, **kwargs)
        self.base_url = base_url.rstrip('/')
        self.api_type = api_type

        logger.info(
            f"Initialized Local provider: model={model_name}, "
            f"url={base_url}, type={api_type}"
        )

    def _convert_messages_ollama(self, messages: List[LLMMessage]) -> List[dict]:
        """Convert messages to Ollama format"""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def _convert_messages_openai(self, messages: List[LLMMessage]) -> List[dict]:
        """Convert messages to OpenAI-compatible format"""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def generate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response using local model

        Args:
            messages: Conversation messages
            temperature: Override temperature
            max_tokens: Override max tokens
            **kwargs: Additional parameters

        Returns:
            LLMResponse
        """
        try:
            logger.debug(f"Generating with local model: {len(messages)} messages")

            if self.api_type == "ollama":
                return self._generate_ollama(messages, temperature, max_tokens, **kwargs)
            elif self.api_type == "openai-compatible":
                return self._generate_openai_compatible(
                    messages, temperature, max_tokens, **kwargs
                )
            else:
                raise LLMError(f"Unsupported API type: {self.api_type}")

        except Exception as e:
            logger.error(f"Local model generation failed: {e}")
            raise LLMError(f"Local model error: {e}")

    def _generate_ollama(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **kwargs
    ) -> LLMResponse:
        """Generate using Ollama API"""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model_name,
            "messages": self._convert_messages_ollama(messages),
            "stream": False,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            }
        }

        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        return LLMResponse(
            content=data["message"]["content"],
            model=data.get("model", self.model_name),
            finish_reason=data.get("done_reason"),
            metadata={"created_at": data.get("created_at")}
        )

    def _generate_openai_compatible(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **kwargs
    ) -> LLMResponse:
        """Generate using OpenAI-compatible API"""
        url = f"{self.base_url}/v1/chat/completions"

        payload = {
            "model": self.model_name,
            "messages": self._convert_messages_openai(messages),
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]
        usage = data.get("usage", {})

        return LLMResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.model_name),
            usage={
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0)
            },
            finish_reason=choice.get("finish_reason"),
            metadata={"id": data.get("id")}
        )

    async def agenerate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """Async version of generate"""
        try:
            logger.debug(f"Async generating with local model")

            if self.api_type == "ollama":
                url = f"{self.base_url}/api/chat"
                payload = {
                    "model": self.model_name,
                    "messages": self._convert_messages_ollama(messages),
                    "stream": False,
                    "options": {
                        "temperature": temperature or self.temperature,
                        "num_predict": max_tokens or self.max_tokens,
                    }
                }
            else:  # openai-compatible
                url = f"{self.base_url}/v1/chat/completions"
                payload = {
                    "model": self.model_name,
                    "messages": self._convert_messages_openai(messages),
                    "temperature": temperature or self.temperature,
                    "max_tokens": max_tokens or self.max_tokens,
                }

            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

            if self.api_type == "ollama":
                return LLMResponse(
                    content=data["message"]["content"],
                    model=data.get("model", self.model_name),
                    finish_reason=data.get("done_reason")
                )
            else:
                choice = data["choices"][0]
                return LLMResponse(
                    content=choice["message"]["content"],
                    model=data.get("model", self.model_name),
                    finish_reason=choice.get("finish_reason")
                )

        except Exception as e:
            logger.error(f"Local model async generation failed: {e}")
            raise LLMError(f"Local model async error: {e}")

    async def stream(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response from local model"""
        logger.debug("Streaming not fully implemented for local models")
        # Fallback to non-streaming
        response = await self.agenerate(messages, temperature, max_tokens, **kwargs)
        yield response.content

    def count_tokens(self, text: str) -> int:
        """
        Approximate token count for local models

        Args:
            text: Input text

        Returns:
            Approximate token count
        """
        # Rough approximation
        return len(text) // 4
