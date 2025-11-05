"""
Qdrant vector store implementation
"""

from typing import List, Dict, Any, Optional
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue
)

from rag_agent.abstractions.vector_store import (
    BaseVectorStore,
    Document,
    SearchResult
)
from rag_agent.utils.exceptions import VectorStoreError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class QdrantVectorStore(BaseVectorStore):
    """
    Qdrant vector store implementation

    Supports both local and cloud Qdrant instances
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        url: str = "http://localhost:6333",
        api_key: Optional[str] = None,
        distance: str = "Cosine",
        **kwargs
    ):
        """
        Initialize Qdrant vector store

        Args:
            collection_name: Collection name
            dimension: Vector dimension
            url: Qdrant server URL
            api_key: API key for cloud Qdrant
            distance: Distance metric (Cosine, Euclidean, Dot)
            **kwargs: Additional parameters
        """
        super().__init__(collection_name, dimension, **kwargs)

        try:
            self.client = QdrantClient(
                url=url,
                api_key=api_key,
                timeout=60
            )
            logger.info(f"Connected to Qdrant at {url}")
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {e}")
            raise VectorStoreError(f"Qdrant connection failed: {e}")

        # Map string to Distance enum
        distance_map = {
            "Cosine": Distance.COSINE,
            "Euclidean": Distance.EUCLID,
            "Dot": Distance.DOT
        }
        self.distance = distance_map.get(distance, Distance.COSINE)

        # Create collection if it doesn't exist
        if not self.collection_exists():
            self.create_collection()

    def create_collection(self, **kwargs) -> None:
        """Create Qdrant collection"""
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dimension,
                    distance=self.distance
                ),
                **kwargs
            )
            logger.info(f"Created Qdrant collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise VectorStoreError(f"Collection creation failed: {e}")

    def delete_collection(self) -> None:
        """Delete Qdrant collection"""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise VectorStoreError(f"Collection deletion failed: {e}")

    def collection_exists(self) -> bool:
        """Check if collection exists"""
        try:
            collections = self.client.get_collections().collections
            return any(col.name == self.collection_name for col in collections)
        except Exception as e:
            logger.error(f"Failed to check collection existence: {e}")
            return False

    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """Add documents to Qdrant"""
        try:
            points = []
            doc_ids = []

            for doc in documents:
                if not doc.embedding:
                    raise VectorStoreError(f"Document {doc.id} has no embedding")

                doc_id = doc.id or str(uuid.uuid4())
                doc_ids.append(doc_id)

                points.append(
                    PointStruct(
                        id=doc_id,
                        vector=doc.embedding,
                        payload={
                            "content": doc.content,
                            **doc.metadata
                        }
                    )
                )

            # Upload in batches
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )

            logger.info(f"Added {len(documents)} documents to Qdrant")
            return doc_ids

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise VectorStoreError(f"Document insertion failed: {e}")

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
        **kwargs
    ) -> List[SearchResult]:
        """Search Qdrant for similar vectors"""
        try:
            # Build filter if provided
            qdrant_filter = None
            if filter_dict:
                conditions = [
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                    for key, value in filter_dict.items()
                ]
                qdrant_filter = Filter(must=conditions)

            # Search
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=qdrant_filter,
                score_threshold=score_threshold,
                **kwargs
            )

            # Convert to SearchResult
            search_results = []
            for result in results:
                doc = Document(
                    id=str(result.id),
                    content=result.payload.get("content", ""),
                    metadata={
                        k: v for k, v in result.payload.items()
                        if k != "content"
                    },
                    embedding=result.vector if hasattr(result, 'vector') else None
                )

                search_results.append(
                    SearchResult(
                        document=doc,
                        score=result.score
                    )
                )

            logger.debug(f"Found {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise VectorStoreError(f"Search error: {e}")

    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from Qdrant"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=document_ids
            )
            logger.info(f"Deleted {len(document_ids)} documents")
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise VectorStoreError(f"Document deletion failed: {e}")

    def get_document(self, document_id: str) -> Optional[Document]:
        """Retrieve document by ID"""
        try:
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[document_id]
            )

            if not result:
                return None

            point = result[0]
            return Document(
                id=str(point.id),
                content=point.payload.get("content", ""),
                metadata={
                    k: v for k, v in point.payload.items()
                    if k != "content"
                },
                embedding=point.vector if hasattr(point, 'vector') else None
            )

        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None

    def update_document(self, document_id: str, document: Document) -> None:
        """Update document in Qdrant"""
        try:
            if not document.embedding:
                raise VectorStoreError("Document must have embedding for update")

            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    PointStruct(
                        id=document_id,
                        vector=document.embedding,
                        payload={
                            "content": document.content,
                            **document.metadata
                        }
                    )
                ]
            )
            logger.info(f"Updated document: {document_id}")

        except Exception as e:
            logger.error(f"Failed to update document: {e}")
            raise VectorStoreError(f"Document update failed: {e}")

    def count(self) -> int:
        """Count documents in collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return info.points_count
        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0
