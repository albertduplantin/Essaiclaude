"""
Unit tests for document processing
"""

import pytest
from rag_agent.document_processing import DocumentChunker, ChunkingStrategy, TextPreprocessor


def test_fixed_chunking():
    """Test fixed-size chunking"""
    chunker = DocumentChunker(
        strategy=ChunkingStrategy.FIXED,
        chunk_size=100,
        chunk_overlap=20
    )

    text = "A" * 250  # 250 characters
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 0
    assert all(len(chunk.content) <= 100 for chunk in chunks)
    assert chunks[0].metadata["chunk_strategy"] == "fixed"


def test_semantic_chunking():
    """Test semantic chunking"""
    chunker = DocumentChunker(
        strategy=ChunkingStrategy.SEMANTIC,
        chunk_size=100,
        chunk_overlap=20
    )

    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 0
    assert chunks[0].metadata["chunk_strategy"] == "semantic"


def test_recursive_chunking():
    """Test recursive chunking"""
    chunker = DocumentChunker(
        strategy=ChunkingStrategy.RECURSIVE,
        chunk_size=50,
        chunk_overlap=10
    )

    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 0
    assert chunks[0].metadata["chunk_strategy"] == "recursive"


def test_text_preprocessor():
    """Test text preprocessing"""
    preprocessor = TextPreprocessor(
        normalize_whitespace=True,
        remove_extra_newlines=True
    )

    text = "Test    text\n\n\n\nwith    extra    whitespace"
    processed = preprocessor.preprocess(text)

    assert "    " not in processed
    assert "\n\n\n" not in processed


def test_max_chunks_limit():
    """Test max chunks limit"""
    chunker = DocumentChunker(
        strategy=ChunkingStrategy.FIXED,
        chunk_size=10,
        chunk_overlap=0,
        max_chunks=5
    )

    text = "A" * 100  # Should create more than 5 chunks
    chunks = chunker.chunk_text(text)

    assert len(chunks) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
