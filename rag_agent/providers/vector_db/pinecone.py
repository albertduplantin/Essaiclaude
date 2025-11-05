"""
Pinecone vector store implementation
"""

from typing import List, Dict, Any, Optional
import uuid
from pinecone import Pinecone, ServerlessSpec

from rag_agent.abstractions.vector_store import (
    BaseVectorStore,
    Document,
    SearchResult
)
from rag_agent.utils.exceptions import VectorStoreError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class PineconeVectorStore(BaseVectorStore):
    """
    Pinecone vector store implementation

    Serverless vector database for production deployments
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        api_key: str,
        environment: str = "us-east-1",
        metric: str = "cosine",
        **kwargs
    ):
        """
        Initialize Pinecone vector store

        Args:
            collection_name: Index name
            dimension: Vector dimension
            api_key: Pinecone API key
            environment: Pinecone environment
            metric: Distance metric (cosine, euclidean, dotproduct)
            **kwargs: Additional parameters
        """
        super().__init__(collection_name, dimension, **kwargs)

        try:
            self.pc = Pinecone(api_key=api_key)
            self.environment = environment
            self.metric = metric
            logger.info(f"Initialized Pinecone client")
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            raise VectorStoreError(f"Pinecone initialization failed: {e}")

        # Create or connect to index
        if not self.collection_exists():
            self.create_collection()

        self.index = self.pc.Index(self.collection_name)

    def create_collection(self, cloud: str = "aws", region: str = "us-east-1", **kwargs) -> None:
        """Create Pinecone index"""
        try:
            self.pc.create_index(
                name=self.collection_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(
                    cloud=cloud,
                    region=region
                ),
                **kwargs
            )
            logger.info(f"Created Pinecone index: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise VectorStoreError(f"Index creation failed: {e}")

    def delete_collection(self) -> None:
        """Delete Pinecone index"""
        try:
            self.pc.delete_index(self.collection_name)
            logger.info(f"Deleted index: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to delete index: {e}")
            raise VectorStoreError(f"Index deletion failed: {e}")

    def collection_exists(self) -> bool:
        """Check if index exists"""
        try:
            indexes = self.pc.list_indexes()
            return self.collection_name in [idx.name for idx in indexes]
        except Exception as e:
            logger.error(f"Failed to check index existence: {e}")
            return False

    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """Add documents to Pinecone"""
        try:
            vectors = []
            doc_ids = []

            for doc in documents:
                if not doc.embedding:
                    raise VectorStoreError(f"Document {doc.id} has no embedding")

                doc_id = doc.id or str(uuid.uuid4())
                doc_ids.append(doc_id)

                vectors.append({
                    "id": doc_id,
                    "values": doc.embedding,
                    "metadata": {
                        "content": doc.content,
                        **doc.metadata
                    }
                })

            # Upsert in batches
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.index.upsert(vectors=batch)

            logger.info(f"Added {len(documents)} documents to Pinecone")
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
        """Search Pinecone for similar vectors"""
        try:
            results = self.index.query(
                vector=query_vector,
                top_k=top_k,
                filter=filter_dict,
                include_metadata=True,
                **kwargs
            )

            search_results = []
            for match in results.matches:
                metadata = match.metadata or {}
                content = metadata.pop("content", "")

                doc = Document(
                    id=match.id,
                    content=content,
                    metadata=metadata
                )

                search_results.append(
                    SearchResult(
                        document=doc,
                        score=match.score
                    )
                )

            logger.debug(f"Found {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise VectorStoreError(f"Search error: {e}")

    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from Pinecone"""
        try:
            self.index.delete(ids=document_ids)
            logger.info(f"Deleted {len(document_ids)} documents")
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise VectorStoreError(f"Document deletion failed: {e}")

    def get_document(self, document_id: str) -> Optional[Document]:
        """Retrieve document by ID"""
        try:
            result = self.index.fetch(ids=[document_id])

            if document_id not in result.vectors:
                return None

            vector_data = result.vectors[document_id]
            metadata = vector_data.metadata or {}
            content = metadata.pop("content", "")

            return Document(
                id=document_id,
                content=content,
                metadata=metadata,
                embedding=vector_data.values
            )

        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None

    def update_document(self, document_id: str, document: Document) -> None:
        """Update document in Pinecone"""
        try:
            if not document.embedding:
                raise VectorStoreError("Document must have embedding for update")

            self.index.upsert(
                vectors=[{
                    "id": document_id,
                    "values": document.embedding,
                    "metadata": {
                        "content": document.content,
                        **document.metadata
                    }
                }]
            )
            logger.info(f"Updated document: {document_id}")

        except Exception as e:
            logger.error(f"Failed to update document: {e}")
            raise VectorStoreError(f"Document update failed: {e}")

    def count(self) -> int:
        """Count documents in index"""
        try:
            stats = self.index.describe_index_stats()
            return stats.total_vector_count
        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0
