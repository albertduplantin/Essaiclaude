"""
Weaviate vector store implementation
"""

from typing import List, Dict, Any, Optional
import uuid
import weaviate
from weaviate.classes.config import Configure, Property, DataType

from rag_agent.abstractions.vector_store import (
    BaseVectorStore,
    Document,
    SearchResult
)
from rag_agent.utils.exceptions import VectorStoreError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class WeaviateVectorStore(BaseVectorStore):
    """
    Weaviate vector store implementation

    Open-source vector database with GraphQL API
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        url: str = "http://localhost:8080",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Weaviate vector store

        Args:
            collection_name: Class name in Weaviate
            dimension: Vector dimension
            url: Weaviate server URL
            api_key: API key for authentication
            **kwargs: Additional parameters
        """
        super().__init__(collection_name, dimension, **kwargs)

        try:
            if api_key:
                auth_config = weaviate.auth.AuthApiKey(api_key=api_key)
                self.client = weaviate.connect_to_custom(
                    http_host=url.replace("http://", "").replace("https://", ""),
                    http_port=8080,
                    http_secure=False,
                    grpc_host=url.replace("http://", "").replace("https://", ""),
                    grpc_port=50051,
                    grpc_secure=False,
                    auth_credentials=auth_config
                )
            else:
                self.client = weaviate.connect_to_local(
                    host=url.replace("http://", "").replace("https://", "")
                )

            logger.info(f"Connected to Weaviate at {url}")
        except Exception as e:
            logger.error(f"Failed to connect to Weaviate: {e}")
            raise VectorStoreError(f"Weaviate connection failed: {e}")

        # Create collection if it doesn't exist
        if not self.collection_exists():
            self.create_collection()

    def create_collection(self, **kwargs) -> None:
        """Create Weaviate class"""
        try:
            self.client.collections.create(
                name=self.collection_name,
                properties=[
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="metadata", data_type=DataType.OBJECT),
                ],
                vectorizer_config=Configure.Vectorizer.none(),
                **kwargs
            )
            logger.info(f"Created Weaviate class: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to create class: {e}")
            raise VectorStoreError(f"Class creation failed: {e}")

    def delete_collection(self) -> None:
        """Delete Weaviate class"""
        try:
            self.client.collections.delete(self.collection_name)
            logger.info(f"Deleted class: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to delete class: {e}")
            raise VectorStoreError(f"Class deletion failed: {e}")

    def collection_exists(self) -> bool:
        """Check if class exists"""
        try:
            return self.client.collections.exists(self.collection_name)
        except Exception as e:
            logger.error(f"Failed to check class existence: {e}")
            return False

    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """Add documents to Weaviate"""
        try:
            collection = self.client.collections.get(self.collection_name)
            doc_ids = []

            with collection.batch.dynamic() as batch:
                for doc in documents:
                    if not doc.embedding:
                        raise VectorStoreError(f"Document {doc.id} has no embedding")

                    doc_id = doc.id or str(uuid.uuid4())
                    doc_ids.append(doc_id)

                    batch.add_object(
                        properties={
                            "content": doc.content,
                            "metadata": doc.metadata
                        },
                        vector=doc.embedding,
                        uuid=doc_id
                    )

            logger.info(f"Added {len(documents)} documents to Weaviate")
            return doc_ids

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise VectorStoreError(f"Document insertion failed: {e}")

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[SearchResult]:
        """Search Weaviate for similar vectors"""
        try:
            collection = self.client.collections.get(self.collection_name)

            # Build filter if provided
            weaviate_filter = None
            if filter_dict:
                # Simple implementation - can be extended
                pass

            # Perform search
            response = collection.query.near_vector(
                near_vector=query_vector,
                limit=top_k,
                return_metadata=['distance'],
                **kwargs
            )

            search_results = []
            for obj in response.objects:
                doc = Document(
                    id=str(obj.uuid),
                    content=obj.properties.get("content", ""),
                    metadata=obj.properties.get("metadata", {})
                )

                # Weaviate returns distance, convert to score (1 / (1 + distance))
                distance = obj.metadata.distance if hasattr(obj.metadata, 'distance') else 0
                score = 1.0 / (1.0 + distance) if distance is not None else 1.0

                search_results.append(
                    SearchResult(
                        document=doc,
                        score=score,
                        distance=distance
                    )
                )

            logger.debug(f"Found {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise VectorStoreError(f"Search error: {e}")

    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from Weaviate"""
        try:
            collection = self.client.collections.get(self.collection_name)
            for doc_id in document_ids:
                collection.data.delete_by_id(doc_id)

            logger.info(f"Deleted {len(document_ids)} documents")
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise VectorStoreError(f"Document deletion failed: {e}")

    def get_document(self, document_id: str) -> Optional[Document]:
        """Retrieve document by ID"""
        try:
            collection = self.client.collections.get(self.collection_name)
            obj = collection.query.fetch_object_by_id(document_id)

            if not obj:
                return None

            return Document(
                id=str(obj.uuid),
                content=obj.properties.get("content", ""),
                metadata=obj.properties.get("metadata", {})
            )

        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None

    def update_document(self, document_id: str, document: Document) -> None:
        """Update document in Weaviate"""
        try:
            if not document.embedding:
                raise VectorStoreError("Document must have embedding for update")

            collection = self.client.collections.get(self.collection_name)
            collection.data.update(
                uuid=document_id,
                properties={
                    "content": document.content,
                    "metadata": document.metadata
                },
                vector=document.embedding
            )
            logger.info(f"Updated document: {document_id}")

        except Exception as e:
            logger.error(f"Failed to update document: {e}")
            raise VectorStoreError(f"Document update failed: {e}")

    def count(self) -> int:
        """Count documents in class"""
        try:
            collection = self.client.collections.get(self.collection_name)
            # Aggregate to count objects
            response = collection.aggregate.over_all(total_count=True)
            return response.total_count
        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0

    def __del__(self):
        """Close Weaviate connection"""
        try:
            if hasattr(self, 'client'):
                self.client.close()
        except:
            pass
