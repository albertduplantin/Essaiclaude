"""
Custom exceptions for RAG Agent
"""


class RAGAgentError(Exception):
    """Base exception for RAG Agent"""
    pass


class DocumentProcessingError(RAGAgentError):
    """Exception raised during document processing"""
    pass


class EmbeddingError(RAGAgentError):
    """Exception raised during embedding generation"""
    pass


class VectorStoreError(RAGAgentError):
    """Exception raised during vector store operations"""
    pass


class LLMError(RAGAgentError):
    """Exception raised during LLM operations"""
    pass


class MemoryError(RAGAgentError):
    """Exception raised during memory operations"""
    pass


class ConfigurationError(RAGAgentError):
    """Exception raised for configuration errors"""
    pass
