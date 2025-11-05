"""
Configuration management for RAG Agent
"""

import os
import yaml
from typing import Optional, Dict, Any
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMConfig(BaseModel):
    """LLM configuration"""
    provider: str = Field(default="openai", description="LLM provider: openai, anthropic, local")
    model_name: str = Field(default="gpt-4-turbo-preview")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2000, ge=1)


class EmbeddingConfig(BaseModel):
    """Embedding configuration"""
    provider: str = Field(default="openai", description="Embedding provider")
    model_name: str = Field(default="text-embedding-3-small")
    dimension: int = Field(default=1536, ge=1)


class VectorDBConfig(BaseModel):
    """Vector database configuration"""
    provider: str = Field(default="qdrant", description="Vector DB: qdrant, pinecone, weaviate")
    collection_name: str = Field(default="rag_documents")
    url: Optional[str] = Field(default="http://localhost:6333")
    api_key: Optional[str] = None



class ChunkingConfig(BaseModel):
    """Document chunking configuration"""
    strategy: str = Field(default="semantic", description="Chunking strategy")
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    max_chunks: int = Field(default=100, ge=1)


class RAGRetrievalConfig(BaseModel):
    """RAG retrieval configuration"""
    top_k: int = Field(default=5, ge=1)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rerank: bool = Field(default=False)
    max_context_length: int = Field(default=4000, ge=100)


class MemoryConfig(BaseModel):
    """Memory configuration"""
    enabled: bool = Field(default=True)
    db_path: str = Field(default="./data/memory.db")
    max_messages: int = Field(default=50, ge=1)


class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field(default="INFO")
    file: str = Field(default="./logs/rag_agent.log")
    format: str = Field(default="json")
    console: bool = Field(default=True)


class RAGConfig(BaseSettings):
    """
    Main configuration class for RAG Agent

    Can be initialized from:
    1. Environment variables (.env file)
    2. YAML configuration file
    3. Direct parameter passing
    """

    # API Keys
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    qdrant_api_key: Optional[str] = Field(default=None, alias="QDRANT_API_KEY")
    pinecone_api_key: Optional[str] = Field(default=None, alias="PINECONE_API_KEY")

    # Component configurations
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_db: VectorDBConfig = Field(default_factory=VectorDBConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RAGRetrievalConfig = Field(default_factory=RAGRetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"

    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "RAGConfig":
        """
        Load configuration from YAML file

        Args:
            config_path: Path to YAML configuration file

        Returns:
            RAGConfig instance
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_file, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)

        # Create config instance
        config = cls()

        # Update from YAML
        if yaml_config:
            if 'llm' in yaml_config:
                config.llm = LLMConfig(**yaml_config['llm'])
            if 'embedding' in yaml_config:
                config.embedding = EmbeddingConfig(**yaml_config['embedding'])
            if 'vector_db' in yaml_config:
                config.vector_db = VectorDBConfig(**yaml_config['vector_db'])
            if 'document_processing' in yaml_config:
                chunking_data = yaml_config['document_processing'].get('chunking', {})
                config.chunking = ChunkingConfig(**chunking_data)
            if 'rag' in yaml_config:
                retrieval_data = yaml_config['rag'].get('retrieval', {})
                config.retrieval = RAGRetrievalConfig(**retrieval_data)
            if 'memory' in yaml_config:
                config.memory = MemoryConfig(**yaml_config['memory'])
            if 'logging' in yaml_config:
                config.logging = LoggingConfig(**yaml_config['logging'])

        # Override with environment variables
        config.openai_api_key = os.getenv("OPENAI_API_KEY", config.openai_api_key)
        config.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", config.anthropic_api_key)
        config.qdrant_api_key = os.getenv("QDRANT_API_KEY", config.qdrant_api_key)
        config.pinecone_api_key = os.getenv("PINECONE_API_KEY", config.pinecone_api_key)

        return config

    def validate_api_keys(self) -> None:
        """Validate that required API keys are present"""
        if self.llm.provider == "openai" and not self.openai_api_key:
            raise ValueError("OpenAI API key is required when using OpenAI provider")
        if self.llm.provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError("Anthropic API key is required when using Anthropic provider")
        if self.vector_db.provider == "qdrant" and self.vector_db.api_key and not self.qdrant_api_key:
            raise ValueError("Qdrant API key is required for cloud Qdrant")
        if self.vector_db.provider == "pinecone" and not self.pinecone_api_key:
            raise ValueError("Pinecone API key is required when using Pinecone")


def load_config(config_path: Optional[str] = None) -> RAGConfig:
    """
    Load configuration from file or environment

    Args:
        config_path: Optional path to YAML config file

    Returns:
        RAGConfig instance
    """
    if config_path:
        return RAGConfig.from_yaml(config_path)

    # Try to load from default config.yaml
    default_config = Path("config.yaml")
    if default_config.exists():
        return RAGConfig.from_yaml(str(default_config))

    # Fall back to environment variables only
    return RAGConfig()
