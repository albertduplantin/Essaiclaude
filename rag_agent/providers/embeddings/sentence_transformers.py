"""
Sentence Transformers embedding provider implementation
"""

from typing import List
from sentence_transformers import SentenceTransformer

from rag_agent.abstractions.embeddings import BaseEmbedding
from rag_agent.utils.exceptions import EmbeddingError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class SentenceTransformerEmbedding(BaseEmbedding):
    """
    Sentence Transformers embedding provider

    Uses local models for embedding generation
    Supports all models from https://www.sbert.net/docs/pretrained_models.html
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        **kwargs
    ):
        """
        Initialize Sentence Transformer model

        Args:
            model_name: Model name from sentence-transformers
            device: Device to use ('cpu', 'cuda', 'mps')
            **kwargs: Additional parameters
        """
        # Common model dimensions
        dimension_map = {
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768,
            "all-MiniLM-L12-v2": 384,
            "paraphrase-multilingual-MiniLM-L12-v2": 384,
            "paraphrase-MiniLM-L6-v2": 384,
        }

        try:
            self.model = SentenceTransformer(model_name, device=device)
            dimension = dimension_map.get(model_name, self.model.get_sentence_embedding_dimension())

            super().__init__(model_name, dimension, **kwargs)
            self.device = device

            logger.info(
                f"Loaded Sentence Transformer model: {model_name}, "
                f"dimension: {dimension}, device: {device}"
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise EmbeddingError(f"Model loading failed: {e}")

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

            embedding = self.model.encode(text, convert_to_numpy=True)
            embedding_list = embedding.tolist()

            logger.debug(f"Generated embedding of dimension {len(embedding_list)}")
            return embedding_list

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise EmbeddingError(f"Sentence Transformer error: {e}")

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
        try:
            if not texts:
                return []

            # Filter out empty texts
            valid_texts = [t for t in texts if t and t.strip()]
            if not valid_texts:
                raise EmbeddingError("No valid texts to embed")

            # Generate embeddings in batch (more efficient)
            embeddings = self.model.encode(
                valid_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=len(valid_texts) > 100
            )

            embeddings_list = embeddings.tolist()
            logger.info(f"Generated {len(embeddings_list)} embeddings")

            return embeddings_list

        except Exception as e:
            logger.error(f"Batch embedding failed: {e}")
            raise EmbeddingError(f"Sentence Transformer batch error: {e}")

    async def aembed_text(self, text: str) -> List[float]:
        """
        Async version of embed_text

        Note: Sentence Transformers is CPU/GPU bound, so this just wraps sync version

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        return self.embed_text(text)

    async def aembed_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Async version of embed_batch

        Note: Sentence Transformers is CPU/GPU bound, so this just wraps sync version

        Args:
            texts: List of input texts
            batch_size: Batch size

        Returns:
            List of embedding vectors
        """
        return self.embed_batch(texts, batch_size)
