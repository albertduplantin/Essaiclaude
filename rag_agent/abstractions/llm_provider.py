"""
Abstract base class for LLM providers

This allows easy swapping between different LLM providers (OpenAI, Anthropic, local models, etc.)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, AsyncIterator
from dataclasses import dataclass


@dataclass
class LLMMessage:
    """Standard message format"""
    role: str  # 'system', 'user', 'assistant'
    content: str


@dataclass
class LLMResponse:
    """Standard LLM response format"""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    finish_reason: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseLLMProvider(ABC):
    """
    Abstract base class for LLM providers

    All LLM providers must implement this interface to ensure
    consistent behavior across different models.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ):
        """
        Initialize LLM provider

        Args:
            model_name: Name of the model to use
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            **kwargs: Additional provider-specific parameters
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.kwargs = kwargs

    @abstractmethod
    def generate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM

        Args:
            messages: List of conversation messages
            temperature: Optional override for temperature
            max_tokens: Optional override for max tokens
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse object
        """
        pass

    @abstractmethod
    async def agenerate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Async version of generate

        Args:
            messages: List of conversation messages
            temperature: Optional override for temperature
            max_tokens: Optional override for max tokens
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse object
        """
        pass

    @abstractmethod
    def stream(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream response from the LLM

        Args:
            messages: List of conversation messages
            temperature: Optional override for temperature
            max_tokens: Optional override for max tokens
            **kwargs: Additional generation parameters

        Yields:
            Chunks of the response text
        """
        pass

    def format_messages(
        self,
        system_prompt: Optional[str] = None,
        user_message: str = "",
        conversation_history: Optional[List[LLMMessage]] = None
    ) -> List[LLMMessage]:
        """
        Helper to format messages in standard format

        Args:
            system_prompt: Optional system prompt
            user_message: Current user message
            conversation_history: Previous messages

        Returns:
            List of formatted LLMMessage objects
        """
        messages = []

        if system_prompt:
            messages.append(LLMMessage(role="system", content=system_prompt))

        if conversation_history:
            messages.extend(conversation_history)

        if user_message:
            messages.append(LLMMessage(role="user", content=user_message))

        return messages

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text

        Args:
            text: Input text

        Returns:
            Number of tokens
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name})"
