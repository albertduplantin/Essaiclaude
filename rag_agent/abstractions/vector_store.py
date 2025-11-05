"""
Abstract base class for vector stores

This allows easy swapping between different vector databases (Qdrant, Pinecone, Weaviate, etc.)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class Document:
    """Document with metadata"""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


@dataclass
class SearchResult:
    """Search result from vector store"""
    document: Document
    score: float
    distance: Optional[float] = None


class BaseVectorStore(ABC):
    """
    Abstract base class for vector stores

    All vector store implementations must implement this interface
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        **kwargs
    ):
        """
        Initialize vector store

        Args:
            collection_name: Name of the collection/index
            dimension: Vector dimension
            **kwargs: Additional provider-specific parameters
        """
        self.collection_name = collection_name
        self.dimension = dimension
        self.kwargs = kwargs

    @abstractmethod
    def create_collection(self, **kwargs) -> None:
        """
        Create a new collection/index

        Args:
            **kwargs: Additional creation parameters
        """
        pass

    @abstractmethod
    def delete_collection(self) -> None:
        """Delete the collection/index"""
        pass

    @abstractmethod
    def collection_exists(self) -> bool:
        """
        Check if collection exists

        Returns:
            True if collection exists
        """
        pass

    @abstractmethod
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to the vector store

        Args:
            documents: List of documents with embeddings
            batch_size: Batch size for insertion

        Returns:
            List of document IDs
        """
        pass

    @abstractmethod
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[SearchResult]:
        """
        Search for similar vectors

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_dict: Metadata filters
            **kwargs: Additional search parameters

        Returns:
            List of search results with scores
        """
        pass

    @abstractmethod
    def delete_documents(self, document_ids: List[str]) -> None:
        """
        Delete documents by IDs

        Args:
            document_ids: List of document IDs to delete
        """
        pass

    @abstractmethod
    def get_document(self, document_id: str) -> Optional[Document]:
        """
        Retrieve a document by ID

        Args:
            document_id: Document ID

        Returns:
            Document if found, None otherwise
        """
        pass

    @abstractmethod
    def update_document(
        self,
        document_id: str,
        document: Document
    ) -> None:
        """
        Update an existing document

        Args:
            document_id: ID of document to update
            document: New document data
        """
        pass

    @abstractmethod
    def count(self) -> int:
        """
        Count total documents in collection

        Returns:
            Number of documents
        """
        pass

    def batch_search(
        self,
        query_vectors: List[List[float]],
        top_k: int = 5,
        **kwargs
    ) -> List[List[SearchResult]]:
        """
        Search multiple queries at once

        Default implementation uses sequential searches.
        Override for batch optimization.

        Args:
            query_vectors: List of query vectors
            top_k: Results per query
            **kwargs: Additional parameters

        Returns:
            List of search results for each query
        """
        results = []
        for query_vector in query_vectors:
            results.append(self.search(query_vector, top_k, **kwargs))
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(collection={self.collection_name})"
