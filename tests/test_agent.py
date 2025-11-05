"""
Unit tests for RAG Agent
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from rag_agent import RAGAgent, RAGConfig
from rag_agent.config import LLMConfig, EmbeddingConfig, VectorDBConfig
from rag_agent.abstractions.llm_provider import LLMResponse, LLMMessage
from rag_agent.abstractions.vector_store import SearchResult, Document


@pytest.fixture
def mock_config():
    """Create a mock configuration"""
    config = RAGConfig()
    config.llm = LLMConfig(provider="openai", model_name="gpt-4")
    config.embedding = EmbeddingConfig(provider="openai", model_name="text-embedding-3-small")
    config.vector_db = VectorDBConfig(provider="qdrant", collection_name="test")
    config.openai_api_key = "test-key"
    return config


@pytest.fixture
def mock_agent(mock_config):
    """Create a mock RAG agent"""
    with patch('rag_agent.agent.OpenAIProvider'), \
         patch('rag_agent.agent.OpenAIEmbedding'), \
         patch('rag_agent.agent.QdrantVectorStore'):

        agent = RAGAgent(config=mock_config)
        return agent


def test_agent_initialization(mock_config):
    """Test agent initialization"""
    with patch('rag_agent.agent.OpenAIProvider'), \
         patch('rag_agent.agent.OpenAIEmbedding'), \
         patch('rag_agent.agent.QdrantVectorStore'):

        agent = RAGAgent(config=mock_config)

        assert agent is not None
        assert agent.config == mock_config
        assert agent.llm is not None
        assert agent.embedding is not None
        assert agent.vector_store is not None


def test_query_without_session(mock_agent):
    """Test querying without session"""
    # Mock embedding
    mock_agent.embedding.embed_text = Mock(return_value=[0.1] * 1536)

    # Mock retrieval
    mock_doc = Document(
        id="test-1",
        content="Test document content",
        metadata={"source": "test"}
    )
    mock_result = SearchResult(document=mock_doc, score=0.9)
    mock_agent.vector_store.search = Mock(return_value=[mock_result])

    # Mock LLM
    mock_agent.llm.generate = Mock(
        return_value=LLMResponse(
            content="This is a test answer",
            model="gpt-4",
            usage={"total_tokens": 100}
        )
    )

    # Query
    response = mock_agent.query("What is this about?")

    assert response is not None
    assert response.answer == "This is a test answer"
    assert len(response.sources) == 1
    assert response.sources[0]["score"] == 0.9


def test_query_with_session(mock_agent):
    """Test querying with session for memory"""
    # Enable memory
    mock_agent.memory = Mock()
    mock_agent.memory.get_conversation_history = Mock(return_value=[])
    mock_agent.memory.add_user_message = Mock()
    mock_agent.memory.add_assistant_message = Mock()

    # Mock components
    mock_agent.embedding.embed_text = Mock(return_value=[0.1] * 1536)
    mock_agent.vector_store.search = Mock(return_value=[])
    mock_agent.llm.generate = Mock(
        return_value=LLMResponse(
            content="Test answer",
            model="gpt-4"
        )
    )

    # Query with session
    response = mock_agent.query("Test query", session_id="test-session")

    assert response.session_id == "test-session"
    mock_agent.memory.add_user_message.assert_called_once()
    mock_agent.memory.add_assistant_message.assert_called_once()


def test_ingest_document(mock_agent):
    """Test document ingestion"""
    # Mock loader
    from rag_agent.document_processing.loader import LoadedDocument
    mock_loaded = LoadedDocument(
        content="Test document content",
        metadata={"file_name": "test.txt"},
        source="test.txt"
    )
    mock_agent.loader.load = Mock(return_value=mock_loaded)

    # Mock preprocessor
    mock_agent.preprocessor.preprocess = Mock(return_value="Processed content")

    # Mock chunker
    from rag_agent.document_processing.chunker import Chunk
    mock_chunk = Chunk(
        content="Test chunk",
        metadata={"chunk_index": 0}
    )
    mock_agent.chunker.chunk_text = Mock(return_value=[mock_chunk])

    # Mock embedding
    mock_agent.embedding.embed_batch = Mock(return_value=[[0.1] * 1536])

    # Mock vector store
    mock_agent.vector_store.add_documents = Mock(return_value=["id-1"])

    # Ingest
    num_chunks = mock_agent.ingest_document("test.txt")

    assert num_chunks == 1
    mock_agent.loader.load.assert_called_once()
    mock_agent.vector_store.add_documents.assert_called_once()


def test_conversation_history(mock_agent):
    """Test conversation history retrieval"""
    # Mock memory with conversation
    mock_agent.memory = Mock()
    mock_messages = [
        LLMMessage(role="user", content="Hello"),
        LLMMessage(role="assistant", content="Hi there!")
    ]
    mock_agent.memory.get_conversation_history = Mock(return_value=mock_messages)

    # Get history
    history = mock_agent.get_conversation_history("test-session")

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_clear_memory(mock_agent):
    """Test memory clearing"""
    mock_agent.memory = Mock()
    mock_agent.memory.clear_session = Mock()

    mock_agent.clear_memory("test-session")

    mock_agent.memory.clear_session.assert_called_once_with("test-session")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
