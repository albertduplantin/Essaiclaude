"""
OpenAI embedding provider implementation
"""

from typing import List, Optional
from openai import OpenAI, AsyncOpenAI

from rag_agent.abstractions.embeddings import BaseEmbedding
from rag_agent.utils.exceptions import EmbeddingError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIEmbedding(BaseEmbedding):
    """
    OpenAI embedding provider

    Supports text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize OpenAI embedding model

        Args:
            model_name: OpenAI embedding model name
            api_key: OpenAI API key
            **kwargs: Additional parameters
        """
        # Model dimensions
        dimension_map = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536
        }
        dimension = dimension_map.get(model_name, 1536)

        super().__init__(model_name, dimension, **kwargs)

        try:
            self.client = OpenAI(api_key=api_key)
            self.async_client = AsyncOpenAI(api_key=api_key)
            logger.info(f"Initialized OpenAI embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise EmbeddingError(f"OpenAI initialization failed: {e}")

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for single text

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        try:
            if not text or not text.strip():
                raise EmbeddingError("Input text cannot be empty")

            response = self.client.embeddings.create(
                model=self.model_name,
                input=text
            )

            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding of dimension {len(embedding)}")

            return embedding

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise EmbeddingError(f"OpenAI embedding error: {e}")

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of input texts
            batch_size: Batch size for API calls

        Returns:
            List of embedding vectors
        """
        try:
            if not texts:
                return []

            # Filter out empty texts
            valid_texts = [t for t in texts if t and t.strip()]
            if not valid_texts:
                raise EmbeddingError("No valid texts to embed")

            all_embeddings = []

            # Process in batches
            for i in range(0, len(valid_texts), batch_size):
                batch = valid_texts[i:i + batch_size]

                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch
                )

                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)

            logger.info(f"Generated {len(all_embeddings)} embeddings")
            return all_embeddings

        except Exception as e:
            logger.error(f"Batch embedding failed: {e}")
            raise EmbeddingError(f"OpenAI batch embedding error: {e}")

    async def aembed_text(self, text: str) -> List[float]:
        """
        Async version of embed_text

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        try:
            if not text or not text.strip():
                raise EmbeddingError("Input text cannot be empty")

            response = await self.async_client.embeddings.create(
                model=self.model_name,
                input=text
            )

            embedding = response.data[0].embedding
            logger.debug(f"Async generated embedding of dimension {len(embedding)}")

            return embedding

        except Exception as e:
            logger.error(f"Async embedding generation failed: {e}")
            raise EmbeddingError(f"OpenAI async embedding error: {e}")

    async def aembed_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Async version of embed_batch

        Args:
            texts: List of input texts
            batch_size: Batch size for API calls

        Returns:
            List of embedding vectors
        """
        try:
            if not texts:
                return []

            valid_texts = [t for t in texts if t and t.strip()]
            if not valid_texts:
                raise EmbeddingError("No valid texts to embed")

            all_embeddings = []

            for i in range(0, len(valid_texts), batch_size):
                batch = valid_texts[i:i + batch_size]

                response = await self.async_client.embeddings.create(
                    model=self.model_name,
                    input=batch
                )

                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)

            logger.info(f"Async generated {len(all_embeddings)} embeddings")
            return all_embeddings

        except Exception as e:
            logger.error(f"Async batch embedding failed: {e}")
            raise EmbeddingError(f"OpenAI async batch embedding error: {e}")
