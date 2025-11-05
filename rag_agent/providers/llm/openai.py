"""
OpenAI LLM Provider implementation
"""

import tiktoken
from typing import List, Optional, AsyncIterator
from openai import OpenAI, AsyncOpenAI

from rag_agent.abstractions.llm_provider import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse
)
from rag_agent.utils.exceptions import LLMError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI LLM provider implementation

    Supports GPT-4, GPT-3.5-turbo, and other OpenAI models
    """

    def __init__(
        self,
        model_name: str = "gpt-4-turbo-preview",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ):
        """
        Initialize OpenAI provider

        Args:
            model_name: OpenAI model name
            api_key: OpenAI API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            **kwargs: Additional OpenAI parameters
        """
        super().__init__(model_name, temperature, max_tokens, **kwargs)

        try:
            self.client = OpenAI(api_key=api_key)
            self.async_client = AsyncOpenAI(api_key=api_key)
            logger.info(f"Initialized OpenAI provider with model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise LLMError(f"Failed to initialize OpenAI: {e}")

        # Initialize tokenizer for this model
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to cl100k_base for unknown models
            self.encoding = tiktoken.get_encoding("cl100k_base")
            logger.warning(f"Unknown model {model_name}, using cl100k_base encoding")

    def _convert_messages(self, messages: List[LLMMessage]) -> List[dict]:
        """Convert LLMMessage to OpenAI format"""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def generate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response using OpenAI API

        Args:
            messages: Conversation messages
            temperature: Override temperature
            max_tokens: Override max tokens
            **kwargs: Additional parameters

        Returns:
            LLMResponse
        """
        try:
            logger.debug(f"Generating response with {len(messages)} messages")

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=self._convert_messages(messages),
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                **{**self.kwargs, **kwargs}
            )

            result = LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                finish_reason=response.choices[0].finish_reason,
                metadata={"id": response.id}
            )

            logger.info(
                f"Generated response: {result.usage['total_tokens']} tokens, "
                f"finish_reason={result.finish_reason}"
            )

            return result

        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise LLMError(f"OpenAI generation error: {e}")

    async def agenerate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """Async version of generate"""
        try:
            logger.debug(f"Async generating response with {len(messages)} messages")

            response = await self.async_client.chat.completions.create(
                model=self.model_name,
                messages=self._convert_messages(messages),
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                **{**self.kwargs, **kwargs}
            )

            result = LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                finish_reason=response.choices[0].finish_reason,
                metadata={"id": response.id}
            )

            logger.info(f"Async generated response: {result.usage['total_tokens']} tokens")

            return result

        except Exception as e:
            logger.error(f"OpenAI async generation failed: {e}")
            raise LLMError(f"OpenAI async generation error: {e}")

    async def stream(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response from OpenAI"""
        try:
            logger.debug(f"Streaming response with {len(messages)} messages")

            stream = await self.async_client.chat.completions.create(
                model=self.model_name,
                messages=self._convert_messages(messages),
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                stream=True,
                **{**self.kwargs, **kwargs}
            )

            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

            logger.info("Streaming completed")

        except Exception as e:
            logger.error(f"OpenAI streaming failed: {e}")
            raise LLMError(f"OpenAI streaming error: {e}")

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken

        Args:
            text: Input text

        Returns:
            Number of tokens
        """
        return len(self.encoding.encode(text))
