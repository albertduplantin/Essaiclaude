"""
Basic usage example for RAG Agent
"""

from rag_agent import RAGAgent, RAGConfig

def main():
    """Basic RAG agent usage example"""

    # Initialize agent with default config
    agent = RAGAgent()

    # Or initialize with custom config
    # config = RAGConfig.from_yaml("config.yaml")
    # agent = RAGAgent(config=config)

    print("RAG Agent initialized successfully!")
    print(f"Using LLM: {agent.llm}")
    print(f"Using Vector Store: {agent.vector_store}")
    print(f"Using Embeddings: {agent.embedding}")
    print()

    # Ingest a document
    print("Ingesting a document...")
    num_chunks = agent.ingest_document("path/to/your/document.pdf")
    print(f"Ingested {num_chunks} chunks")
    print()

    # Or ingest a directory
    # num_chunks = agent.ingest_directory("path/to/documents/")

    # Query without session (no conversation history)
    print("Querying without session...")
    response = agent.query("What is the main topic of the document?")
    print(f"Answer: {response.answer}")
    print(f"Number of sources: {len(response.sources)}")
    print()

    # Query with session (maintains conversation history)
    print("Querying with session...")
    session_id = "user_123"

    response1 = agent.query(
        "What is machine learning?",
        session_id=session_id
    )
    print(f"Q1: {response1.answer[:100]}...")
    print()

    response2 = agent.query(
        "Can you give me more details about that?",
        session_id=session_id
    )
    print(f"Q2: {response2.answer[:100]}...")
    print()

    # View conversation history
    print("Conversation history:")
    history = agent.get_conversation_history(session_id)
    for msg in history:
        print(f"{msg['role']}: {msg['content'][:50]}...")
    print()

    # Clear memory when done
    agent.clear_memory(session_id)
    print("Memory cleared!")


if __name__ == "__main__":
    main()
