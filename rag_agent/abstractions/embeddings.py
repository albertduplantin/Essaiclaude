"""
Abstract base class for embedding models
"""

from abc import ABC, abstractmethod
from typing import List, Optional


class BaseEmbedding(ABC):
    """
    Abstract base class for embedding models

    Supports different embedding providers (OpenAI, Sentence Transformers, etc.)
    """

    def __init__(
        self,
        model_name: str,
        dimension: int,
        **kwargs
    ):
        """
        Initialize embedding model

        Args:
            model_name: Name of the embedding model
            dimension: Embedding dimension
            **kwargs: Additional model parameters
        """
        self.model_name = model_name
        self.dimension = dimension
        self.kwargs = kwargs

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        pass

    @abstractmethod
    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of input texts
            batch_size: Batch size for processing

        Returns:
            List of embedding vectors
        """
        pass

    @abstractmethod
    async def aembed_text(self, text: str) -> List[float]:
        """
        Async version of embed_text

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        pass

    @abstractmethod
    async def aembed_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Async version of embed_batch

        Args:
            texts: List of input texts
            batch_size: Batch size

        Returns:
            List of embedding vectors
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name}, dim={self.dimension})"
