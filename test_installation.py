"""
Script de test d'installation

Vérifie que tous les composants du RAG Agent sont correctement installés
"""

import sys


def test_imports():
    """Test que tous les modules peuvent être importés"""
    print("Test des imports...")

    try:
        # Core imports
        from rag_agent import RAGAgent, RAGConfig
        print("✓ RAG Agent core imports")

        # Configuration
        from rag_agent.config import (
            LLMConfig, EmbeddingConfig, VectorDBConfig,
            ChunkingConfig, RAGRetrievalConfig
        )
        print("✓ Configuration modules")

        # Abstractions
        from rag_agent.abstractions import (
            BaseLLMProvider, BaseVectorStore, BaseEmbedding
        )
        print("✓ Abstractions")

        # LLM Providers
        from rag_agent.providers.llm import (
            OpenAIProvider, AnthropicProvider, LocalModelProvider
        )
        print("✓ LLM Providers")

        # Vector Store Providers
        from rag_agent.providers.vector_db import (
            QdrantVectorStore, PineconeVectorStore, WeaviateVectorStore
        )
        print("✓ Vector Store Providers")

        # Embedding Providers
        from rag_agent.providers.embeddings import (
            OpenAIEmbedding, SentenceTransformerEmbedding
        )
        print("✓ Embedding Providers")

        # Document Processing
        from rag_agent.document_processing import (
            DocumentLoader, DocumentChunker, TextPreprocessor
        )
        print("✓ Document Processing")

        # Memory
        from rag_agent.memory import MemoryManager, ConversationStore
        print("✓ Memory Management")

        print("\n✓ Tous les imports réussis !")
        return True

    except ImportError as e:
        print(f"\n✗ Erreur d'import: {e}")
        print("\nAssurez-vous d'avoir installé toutes les dépendances:")
        print("  pip install -r requirements.txt")
        return False


def test_config_loading():
    """Test le chargement de la configuration"""
    print("\nTest du chargement de configuration...")

    try:
        from rag_agent import RAGConfig

        # Test création config par défaut
        config = RAGConfig()
        print("✓ Configuration par défaut créée")

        # Test des valeurs
        assert config.llm.provider is not None
        assert config.embedding.provider is not None
        assert config.vector_db.provider is not None
        print("✓ Valeurs de configuration valides")

        # Test chargement YAML si disponible
        from pathlib import Path
        if Path("config.yaml").exists():
            config_yaml = RAGConfig.from_yaml("config.yaml")
            print("✓ Configuration YAML chargée")
        else:
            print("ℹ config.yaml non trouvé (optionnel)")

        print("\n✓ Configuration OK !")
        return True

    except Exception as e:
        print(f"\n✗ Erreur de configuration: {e}")
        return False


def test_dependencies():
    """Test les dépendances externes"""
    print("\nTest des dépendances externes...")

    dependencies = [
        ("langgraph", "LangGraph"),
        ("langchain", "LangChain"),
        ("qdrant_client", "Qdrant Client"),
        ("openai", "OpenAI"),
        ("anthropic", "Anthropic"),
        ("sentence_transformers", "Sentence Transformers"),
        ("pypdf", "PyPDF"),
        ("docx", "python-docx"),
        ("pydantic", "Pydantic"),
        ("yaml", "PyYAML"),
    ]

    missing = []
    for module, name in dependencies:
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - MANQUANT")
            missing.append(name)

    if missing:
        print(f"\n✗ Dépendances manquantes: {', '.join(missing)}")
        print("Installez avec: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ Toutes les dépendances installées !")
        return True


def test_basic_functionality():
    """Test les fonctionnalités de base"""
    print("\nTest des fonctionnalités de base...")

    try:
        # Test chunking
        from rag_agent.document_processing import DocumentChunker, ChunkingStrategy

        chunker = DocumentChunker(
            strategy=ChunkingStrategy.SEMANTIC,
            chunk_size=100
        )
        chunks = chunker.chunk_text("Test text. " * 50)
        assert len(chunks) > 0
        print("✓ Chunking fonctionne")

        # Test preprocessing
        from rag_agent.document_processing import TextPreprocessor

        preprocessor = TextPreprocessor()
        text = preprocessor.preprocess("Test    text\n\n\n\nwith whitespace")
        assert len(text) > 0
        print("✓ Preprocessing fonctionne")

        # Test memory store
        from rag_agent.memory import ConversationStore
        import tempfile
        import os

        temp_db = os.path.join(tempfile.gettempdir(), "test_memory.db")
        store = ConversationStore(temp_db)
        store.create_session("test")
        store.add_message("test", "user", "Hello")
        messages = store.get_messages("test")
        assert len(messages) == 1
        # Cleanup
        os.remove(temp_db)
        print("✓ Memory store fonctionne")

        print("\n✓ Fonctionnalités de base OK !")
        return True

    except Exception as e:
        print(f"\n✗ Erreur de fonctionnalité: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("Test d'installation RAG Agent")
    print("=" * 60)

    results = []

    results.append(("Imports", test_imports()))
    results.append(("Configuration", test_config_loading()))
    results.append(("Dépendances", test_dependencies()))
    results.append(("Fonctionnalités", test_basic_functionality()))

    print("\n" + "=" * 60)
    print("Résumé des tests")
    print("=" * 60)

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name}: {status}")

    all_passed = all(result[1] for result in results)

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ Installation complète et fonctionnelle !")
        print("\nVous pouvez maintenant:")
        print("  1. Configurer vos clés API dans .env")
        print("  2. Lancer Qdrant: docker run -p 6333:6333 qdrant/qdrant")
        print("  3. Voir les exemples: python examples/basic_usage.py")
        print("  4. Lire le guide: QUICKSTART.md")
        return 0
    else:
        print("✗ Certains tests ont échoué")
        print("\nVeuillez corriger les erreurs ci-dessus avant de continuer")
        return 1


if __name__ == "__main__":
    sys.exit(main())
