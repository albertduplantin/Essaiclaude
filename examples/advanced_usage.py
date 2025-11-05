"""
Advanced usage examples for RAG Agent
"""

from rag_agent import RAGAgent, RAGConfig
from rag_agent.config import (
    LLMConfig,
    EmbeddingConfig,
    VectorDBConfig,
    ChunkingConfig,
    RAGRetrievalConfig
)


def example_custom_configuration():
    """Example: Using custom configuration"""
    print("=== Custom Configuration Example ===\n")

    # Create custom config programmatically
    config = RAGConfig()

    # Configure LLM
    config.llm = LLMConfig(
        provider="openai",
        model_name="gpt-4-turbo-preview",
        temperature=0.5,
        max_tokens=1500
    )

    # Configure embeddings
    config.embedding = EmbeddingConfig(
        provider="openai",
        model_name="text-embedding-3-small",
        dimension=1536
    )

    # Configure vector DB
    config.vector_db = VectorDBConfig(
        provider="qdrant",
        collection_name="my_documents",
        url="http://localhost:6333"
    )

    # Configure chunking
    config.chunking = ChunkingConfig(
        strategy="semantic",
        chunk_size=800,
        chunk_overlap=150
    )

    # Configure retrieval
    config.retrieval = RAGRetrievalConfig(
        top_k=3,
        similarity_threshold=0.75
    )

    # Create agent with custom config
    agent = RAGAgent(config=config)
    print(f"Agent created with custom configuration")
    print(f"Chunk strategy: {agent.chunker.strategy.value}")
    print(f"Top K: {agent.config.retrieval.top_k}\n")


def example_multiple_documents():
    """Example: Ingesting multiple documents"""
    print("=== Multiple Documents Example ===\n")

    agent = RAGAgent()

    # Ingest individual documents with metadata
    docs_to_ingest = [
        ("doc1.pdf", {"category": "technical", "author": "John Doe"}),
        ("doc2.txt", {"category": "tutorial", "author": "Jane Smith"}),
        ("doc3.docx", {"category": "research", "author": "Bob Johnson"}),
    ]

    total_chunks = 0
    for file_path, metadata in docs_to_ingest:
        try:
            chunks = agent.ingest_document(file_path, metadata=metadata)
            total_chunks += chunks
            print(f"Ingested {file_path}: {chunks} chunks")
        except Exception as e:
            print(f"Failed to ingest {file_path}: {e}")

    print(f"\nTotal chunks ingested: {total_chunks}\n")


def example_conversation_flow():
    """Example: Multi-turn conversation with memory"""
    print("=== Conversation Flow Example ===\n")

    agent = RAGAgent()
    session_id = "conversation_001"

    # Simulate a conversation
    questions = [
        "What are the key concepts in the document?",
        "Can you explain the first concept in more detail?",
        "How does it relate to the other concepts?",
        "What are the practical applications?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"Q{i}: {question}")

        response = agent.query(
            query=question,
            session_id=session_id,
            include_history=True  # Include conversation context
        )

        print(f"A{i}: {response.answer[:150]}...")
        print(f"Sources used: {len(response.sources)}")
        print()

    # Review full conversation
    print("Full conversation history:")
    history = agent.get_conversation_history(session_id)
    print(f"Total messages: {len(history)}\n")


def example_different_providers():
    """Example: Switching between different providers"""
    print("=== Different Providers Example ===\n")

    # OpenAI configuration
    openai_config = RAGConfig()
    openai_config.llm.provider = "openai"
    openai_config.embedding.provider = "openai"
    openai_config.vector_db.provider = "qdrant"

    agent_openai = RAGAgent(config=openai_config)
    print("Created agent with OpenAI LLM + OpenAI Embeddings + Qdrant")

    # Anthropic configuration
    anthropic_config = RAGConfig()
    anthropic_config.llm.provider = "anthropic"
    anthropic_config.llm.model_name = "claude-3-sonnet-20240229"
    anthropic_config.embedding.provider = "sentence-transformers"
    anthropic_config.embedding.model_name = "all-MiniLM-L6-v2"
    anthropic_config.vector_db.provider = "qdrant"

    agent_anthropic = RAGAgent(config=anthropic_config)
    print("Created agent with Anthropic LLM + Sentence Transformers + Qdrant")

    # Local model configuration
    local_config = RAGConfig()
    local_config.llm.provider = "local"
    local_config.embedding.provider = "sentence-transformers"
    local_config.vector_db.provider = "qdrant"

    agent_local = RAGAgent(config=local_config)
    print("Created agent with Local LLM + Sentence Transformers + Qdrant\n")


def example_batch_processing():
    """Example: Batch processing multiple queries"""
    print("=== Batch Processing Example ===\n")

    agent = RAGAgent()

    queries = [
        "What is the main conclusion?",
        "What methodology was used?",
        "What are the limitations?",
        "What future work is suggested?"
    ]

    results = []
    for query in queries:
        response = agent.query(query)
        results.append({
            "query": query,
            "answer": response.answer,
            "num_sources": len(response.sources)
        })

    print("Batch processing complete!")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['query']}")
        print(f"   Answer: {result['answer'][:100]}...")
        print(f"   Sources: {result['num_sources']}")


def main():
    """Run all examples"""
    try:
        example_custom_configuration()
        # example_multiple_documents()
        # example_conversation_flow()
        # example_different_providers()
        # example_batch_processing()

        print("\nAll examples completed successfully!")

    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
