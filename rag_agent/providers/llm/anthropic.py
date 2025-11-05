"""
Anthropic (Claude) LLM Provider implementation
"""

from typing import List, Optional, AsyncIterator
from anthropic import Anthropic, AsyncAnthropic

from rag_agent.abstractions.llm_provider import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse
)
from rag_agent.utils.exceptions import LLMError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class AnthropicProvider(BaseLLMProvider):
    """
    Anthropic Claude LLM provider implementation

    Supports Claude 3 models (Opus, Sonnet, Haiku)
    """

    def __init__(
        self,
        model_name: str = "claude-3-sonnet-20240229",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ):
        """
        Initialize Anthropic provider

        Args:
            model_name: Claude model name
            api_key: Anthropic API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            **kwargs: Additional Anthropic parameters
        """
        super().__init__(model_name, temperature, max_tokens, **kwargs)

        try:
            self.client = Anthropic(api_key=api_key)
            self.async_client = AsyncAnthropic(api_key=api_key)
            logger.info(f"Initialized Anthropic provider with model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
            raise LLMError(f"Failed to initialize Anthropic: {e}")

    def _convert_messages(self, messages: List[LLMMessage]) -> tuple:
        """
        Convert LLMMessage to Anthropic format

        Anthropic requires system prompt separate from messages
        """
        system_prompt = None
        converted_messages = []

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                converted_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })

        return system_prompt, converted_messages

    def generate(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response using Anthropic API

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

            system_prompt, converted_messages = self._convert_messages(messages)

            # Build API call parameters
            api_params = {
                "model": self.model_name,
                "messages": converted_messages,
                "temperature": temperature or self.temperature,
                "max_tokens": max_tokens or self.max_tokens,
                **{**self.kwargs, **kwargs}
            }

            if system_prompt:
                api_params["system"] = system_prompt

            response = self.client.messages.create(**api_params)

            result = LLMResponse(
                content=response.content[0].text,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.input_tokens + response.usage.output_tokens
                },
                finish_reason=response.stop_reason,
                metadata={"id": response.id}
            )

            logger.info(
                f"Generated response: {result.usage['total_tokens']} tokens, "
                f"finish_reason={result.finish_reason}"
            )

            return result

        except Exception as e:
            logger.error(f"Anthropic generation failed: {e}")
            raise LLMError(f"Anthropic generation error: {e}")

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

            system_prompt, converted_messages = self._convert_messages(messages)

            api_params = {
                "model": self.model_name,
                "messages": converted_messages,
                "temperature": temperature or self.temperature,
                "max_tokens": max_tokens or self.max_tokens,
                **{**self.kwargs, **kwargs}
            }

            if system_prompt:
                api_params["system"] = system_prompt

            response = await self.async_client.messages.create(**api_params)

            result = LLMResponse(
                content=response.content[0].text,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.input_tokens + response.usage.output_tokens
                },
                finish_reason=response.stop_reason,
                metadata={"id": response.id}
            )

            logger.info(f"Async generated response: {result.usage['total_tokens']} tokens")

            return result

        except Exception as e:
            logger.error(f"Anthropic async generation failed: {e}")
            raise LLMError(f"Anthropic async generation error: {e}")

    async def stream(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response from Anthropic"""
        try:
            logger.debug(f"Streaming response with {len(messages)} messages")

            system_prompt, converted_messages = self._convert_messages(messages)

            api_params = {
                "model": self.model_name,
                "messages": converted_messages,
                "temperature": temperature or self.temperature,
                "max_tokens": max_tokens or self.max_tokens,
                **{**self.kwargs, **kwargs}
            }

            if system_prompt:
                api_params["system"] = system_prompt

            async with self.async_client.messages.stream(**api_params) as stream:
                async for text in stream.text_stream:
                    yield text

            logger.info("Streaming completed")

        except Exception as e:
            logger.error(f"Anthropic streaming failed: {e}")
            raise LLMError(f"Anthropic streaming error: {e}")

    def count_tokens(self, text: str) -> int:
        """
        Count tokens for Anthropic models

        Anthropic uses similar tokenization to OpenAI's cl100k_base
        This is an approximation.

        Args:
            text: Input text

        Returns:
            Approximate number of tokens
        """
        # Rough approximation: ~4 characters per token
        # For production, use Anthropic's tokenizer when available
        return len(text) // 4
