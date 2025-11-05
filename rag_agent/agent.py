"""
Main RAG Agent implementation using LangGraph
"""

from typing import List, Dict, Any, Optional, TypedDict
from dataclasses import dataclass
import uuid
from pathlib import Path

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from rag_agent.config import RAGConfig, load_config
from rag_agent.abstractions.llm_provider import BaseLLMProvider, LLMMessage
from rag_agent.abstractions.vector_store import BaseVectorStore, Document, SearchResult
from rag_agent.abstractions.embeddings import BaseEmbedding
from rag_agent.providers.llm import OpenAIProvider, AnthropicProvider, LocalModelProvider
from rag_agent.providers.vector_db import QdrantVectorStore, PineconeVectorStore, WeaviateVectorStore
from rag_agent.providers.embeddings import OpenAIEmbedding, SentenceTransformerEmbedding
from rag_agent.document_processing import DocumentLoader, DocumentChunker, ChunkingStrategy, TextPreprocessor
from rag_agent.memory import MemoryManager, ConversationStore
from rag_agent.utils.logger import setup_logger, get_logger
from rag_agent.utils.exceptions import RAGAgentError, ConfigurationError

logger = get_logger(__name__)


class RAGState(TypedDict):
    """State for RAG graph"""
    query: str
    session_id: Optional[str]
    conversation_history: List[LLMMessage]
    query_embedding: Optional[List[float]]
    retrieved_documents: List[SearchResult]
    context: str
    response: str
    metadata: Dict[str, Any]


@dataclass
class RAGResponse:
    """Response from RAG agent"""
    answer: str
    sources: List[Dict[str, Any]]
    session_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class RAGAgent:
    """
    Main RAG Agent using LangGraph

    Orchestrates the complete RAG pipeline:
    1. Query embedding
    2. Document retrieval
    3. Context preparation
    4. LLM generation
    5. Memory management
    """

    def __init__(self, config: Optional[RAGConfig] = None, config_path: Optional[str] = None):
        """
        Initialize RAG Agent

        Args:
            config: RAGConfig instance
            config_path: Path to config file (if config not provided)
        """
        # Load configuration
        if config is None:
            config = load_config(config_path)

        self.config = config
        config.validate_api_keys()

        # Setup logging
        setup_logger(
            level=config.logging.level,
            log_file=config.logging.file,
            log_format=config.logging.format,
            console=config.logging.console
        )

        logger.info("Initializing RAG Agent")

        # Initialize components
        self.llm = self._create_llm_provider()
        self.embedding = self._create_embedding_provider()
        self.vector_store = self._create_vector_store()

        # Document processing
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker(
            strategy=ChunkingStrategy(self.config.chunking.strategy),
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            max_chunks=self.config.chunking.max_chunks
        )
        self.preprocessor = TextPreprocessor()

        # Memory
        if self.config.memory.enabled:
            store = ConversationStore(self.config.memory.db_path)
            self.memory = MemoryManager(
                store=store,
                max_messages=self.config.memory.max_messages
            )
        else:
            self.memory = None

        # Build LangGraph
        self.graph = self._build_graph()

        logger.info("RAG Agent initialized successfully")

    def _create_llm_provider(self) -> BaseLLMProvider:
        """Create LLM provider based on config"""
        provider = self.config.llm.provider.lower()

        if provider == "openai":
            return OpenAIProvider(
                model_name=self.config.llm.model_name,
                api_key=self.config.openai_api_key,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens
            )
        elif provider == "anthropic":
            return AnthropicProvider(
                model_name=self.config.llm.model_name,
                api_key=self.config.anthropic_api_key,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens
            )
        elif provider == "local":
            return LocalModelProvider(
                model_name=self.config.llm.model_name,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens
            )
        else:
            raise ConfigurationError(f"Unknown LLM provider: {provider}")

    def _create_embedding_provider(self) -> BaseEmbedding:
        """Create embedding provider based on config"""
        provider = self.config.embedding.provider.lower()

        if provider == "openai":
            return OpenAIEmbedding(
                model_name=self.config.embedding.model_name,
                api_key=self.config.openai_api_key
            )
        elif provider == "sentence-transformers" or provider == "sentence_transformers":
            return SentenceTransformerEmbedding(
                model_name=self.config.embedding.model_name
            )
        else:
            raise ConfigurationError(f"Unknown embedding provider: {provider}")

    def _create_vector_store(self) -> BaseVectorStore:
        """Create vector store based on config"""
        provider = self.config.vector_db.provider.lower()

        if provider == "qdrant":
            return QdrantVectorStore(
                collection_name=self.config.vector_db.collection_name,
                dimension=self.embedding.dimension,
                url=self.config.vector_db.url,
                api_key=self.config.qdrant_api_key
            )
        elif provider == "pinecone":
            return PineconeVectorStore(
                collection_name=self.config.vector_db.collection_name,
                dimension=self.embedding.dimension,
                api_key=self.config.pinecone_api_key
            )
        elif provider == "weaviate":
            return WeaviateVectorStore(
                collection_name=self.config.vector_db.collection_name,
                dimension=self.embedding.dimension,
                url=self.config.vector_db.url
            )
        else:
            raise ConfigurationError(f"Unknown vector DB provider: {provider}")

    def _build_graph(self) -> StateGraph:
        """Build LangGraph for RAG pipeline"""
        workflow = StateGraph(RAGState)

        # Define nodes
        workflow.add_node("embed_query", self._embed_query_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)

        # Define edges
        workflow.set_entry_point("embed_query")
        workflow.add_edge("embed_query", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        # Compile graph
        return workflow.compile()

    def _embed_query_node(self, state: RAGState) -> RAGState:
        """Node: Embed the query"""
        logger.debug("Embedding query")

        query_embedding = self.embedding.embed_text(state["query"])
        state["query_embedding"] = query_embedding
        state["metadata"]["query_embedding_dim"] = len(query_embedding)

        return state

    def _retrieve_node(self, state: RAGState) -> RAGState:
        """Node: Retrieve relevant documents"""
        logger.debug("Retrieving documents")

        results = self.vector_store.search(
            query_vector=state["query_embedding"],
            top_k=self.config.retrieval.top_k
        )

        # Filter by similarity threshold
        filtered_results = [
            r for r in results
            if r.score >= self.config.retrieval.similarity_threshold
        ]

        state["retrieved_documents"] = filtered_results
        state["metadata"]["num_retrieved"] = len(filtered_results)

        # Build context from retrieved documents
        context_parts = []
        for i, result in enumerate(filtered_results, 1):
            context_parts.append(
                f"[Document {i}] (Score: {result.score:.3f})\n"
                f"{result.document.content}\n"
            )

        state["context"] = "\n".join(context_parts)

        logger.info(f"Retrieved {len(filtered_results)} relevant documents")

        return state

    def _generate_node(self, state: RAGState) -> RAGState:
        """Node: Generate response using LLM"""
        logger.debug("Generating response")

        # Build prompt
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.

Use the context documents below to answer the user's question. If the answer cannot be found in the context, say so clearly.

Always cite which document(s) you used to answer the question."""

        user_prompt = f"""Context:
{state["context"]}

Question: {state["query"]}

Please provide a comprehensive answer based on the context above."""

        # Prepare messages
        messages = [
            LLMMessage(role="system", content=system_prompt),
        ]

        # Add conversation history if available
        if state.get("conversation_history"):
            messages.extend(state["conversation_history"])

        messages.append(LLMMessage(role="user", content=user_prompt))

        # Generate response
        response = self.llm.generate(messages)

        state["response"] = response.content
        state["metadata"]["llm_model"] = response.model
        state["metadata"]["llm_usage"] = response.usage

        logger.info("Generated response")

        return state

    def query(
        self,
        query: str,
        session_id: Optional[str] = None,
        include_history: bool = True
    ) -> RAGResponse:
        """
        Query the RAG agent

        Args:
            query: User query
            session_id: Optional session ID for conversation history
            include_history: Whether to include conversation history

        Returns:
            RAGResponse with answer and sources
        """
        logger.info(f"Processing query: {query[:100]}...")

        # Get conversation history
        conversation_history = []
        if self.memory and session_id and include_history:
            conversation_history = self.memory.get_conversation_history(session_id)

        # Initialize state
        initial_state: RAGState = {
            "query": query,
            "session_id": session_id,
            "conversation_history": conversation_history,
            "query_embedding": None,
            "retrieved_documents": [],
            "context": "",
            "response": "",
            "metadata": {}
        }

        # Run graph
        final_state = self.graph.invoke(initial_state)

        # Save to memory
        if self.memory and session_id:
            self.memory.add_user_message(session_id, query)
            self.memory.add_assistant_message(session_id, final_state["response"])

        # Build response
        sources = [
            {
                "content": doc.document.content[:200] + "..." if len(doc.document.content) > 200 else doc.document.content,
                "score": doc.score,
                "metadata": doc.document.metadata
            }
            for doc in final_state["retrieved_documents"]
        ]

        return RAGResponse(
            answer=final_state["response"],
            sources=sources,
            session_id=session_id,
            metadata=final_state["metadata"]
        )

    def ingest_document(self, file_path: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        Ingest a single document

        Args:
            file_path: Path to document
            metadata: Optional metadata

        Returns:
            Number of chunks ingested
        """
        logger.info(f"Ingesting document: {file_path}")

        # Load document
        loaded_doc = self.loader.load(file_path)

        # Preprocess
        processed_text = self.preprocessor.preprocess(loaded_doc.content)

        # Chunk
        chunks = self.chunker.chunk_text(
            processed_text,
            metadata={**loaded_doc.metadata, **(metadata or {})}
        )

        # Create embeddings
        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding.embed_batch(chunk_texts)

        # Create documents
        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            doc = Document(
                id=str(uuid.uuid4()),
                content=chunk.content,
                metadata=chunk.metadata,
                embedding=embedding
            )
            documents.append(doc)

        # Add to vector store
        self.vector_store.add_documents(documents)

        logger.info(f"Ingested {len(documents)} chunks from {file_path}")
        return len(documents)

    def ingest_directory(self, directory_path: str, recursive: bool = True) -> int:
        """
        Ingest all documents from directory

        Args:
            directory_path: Path to directory
            recursive: Whether to search recursively

        Returns:
            Total number of chunks ingested
        """
        logger.info(f"Ingesting directory: {directory_path}")

        loaded_docs = self.loader.load_directory(directory_path, recursive=recursive)

        total_chunks = 0
        for loaded_doc in loaded_docs:
            try:
                # Preprocess
                processed_text = self.preprocessor.preprocess(loaded_doc.content)

                # Chunk
                chunks = self.chunker.chunk_text(processed_text, metadata=loaded_doc.metadata)

                # Embed and store
                chunk_texts = [chunk.content for chunk in chunks]
                embeddings = self.embedding.embed_batch(chunk_texts)

                documents = []
                for chunk, embedding in zip(chunks, embeddings):
                    doc = Document(
                        id=str(uuid.uuid4()),
                        content=chunk.content,
                        metadata=chunk.metadata,
                        embedding=embedding
                    )
                    documents.append(doc)

                self.vector_store.add_documents(documents)
                total_chunks += len(documents)

            except Exception as e:
                logger.error(f"Failed to ingest {loaded_doc.source}: {e}")
                continue

        logger.info(f"Ingested {total_chunks} total chunks from directory")
        return total_chunks

    def get_conversation_history(self, session_id: str) -> List[Dict[str, str]]:
        """
        Get conversation history for session

        Args:
            session_id: Session identifier

        Returns:
            List of messages
        """
        if not self.memory:
            return []

        messages = self.memory.get_conversation_history(session_id)
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def clear_memory(self, session_id: str) -> None:
        """
        Clear conversation memory for session

        Args:
            session_id: Session identifier
        """
        if self.memory:
            self.memory.clear_session(session_id)
            logger.info(f"Cleared memory for session: {session_id}")
