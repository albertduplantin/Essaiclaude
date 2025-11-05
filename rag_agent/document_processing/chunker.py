"""
Intelligent document chunking strategies
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import re

from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class ChunkingStrategy(str, Enum):
    """Available chunking strategies"""
    FIXED = "fixed"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"


@dataclass
class Chunk:
    """Text chunk with metadata"""
    content: str
    metadata: Dict[str, Any]
    chunk_id: Optional[str] = None


class DocumentChunker:
    """
    Intelligent document chunking

    Supports multiple strategies:
    - Fixed: Fixed-size chunks with overlap
    - Semantic: Split on semantic boundaries (paragraphs, sentences)
    - Recursive: Recursively split on separators
    """

    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_chunks: Optional[int] = None,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize chunker

        Args:
            strategy: Chunking strategy
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            max_chunks: Maximum number of chunks (None for unlimited)
            separators: Custom separators for recursive strategy
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks

        # Default separators (ordered by priority)
        self.separators = separators or [
            "\n\n\n",  # Multiple blank lines
            "\n\n",    # Double newline (paragraph)
            "\n",      # Single newline
            ". ",      # Sentence
            "! ",
            "? ",
            "; ",
            ", ",
            " ",       # Word
            ""         # Character
        ]

    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """
        Chunk text using configured strategy

        Args:
            text: Input text
            metadata: Optional metadata to include in chunks

        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for chunking")
            return []

        metadata = metadata or {}

        logger.info(
            f"Chunking text: {len(text)} chars, "
            f"strategy={self.strategy.value}, "
            f"size={self.chunk_size}"
        )

        if self.strategy == ChunkingStrategy.FIXED:
            chunks = self._chunk_fixed(text, metadata)
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            chunks = self._chunk_semantic(text, metadata)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            chunks = self._chunk_recursive(text, metadata)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")

        # Apply max_chunks limit if specified
        if self.max_chunks and len(chunks) > self.max_chunks:
            logger.warning(
                f"Truncating chunks from {len(chunks)} to {self.max_chunks}"
            )
            chunks = chunks[:self.max_chunks]

        logger.info(f"Created {len(chunks)} chunks")
        return chunks

    def _chunk_fixed(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Fixed-size chunking with overlap"""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunk_meta = {
                    **metadata,
                    "chunk_index": len(chunks),
                    "chunk_strategy": "fixed",
                    "start_pos": start,
                    "end_pos": end
                }

                chunks.append(Chunk(
                    content=chunk_text.strip(),
                    metadata=chunk_meta
                ))

            # Move forward by chunk_size - overlap
            start += self.chunk_size - self.chunk_overlap

        return chunks

    def _chunk_semantic(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Semantic chunking - split on natural boundaries

        Prioritizes:
        1. Paragraph boundaries (\n\n)
        2. Sentence boundaries
        3. Falls back to word boundaries
        """
        # First, split on paragraphs
        paragraphs = re.split(r'\n\n+', text)

        chunks = []
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_length = len(para)

            # If adding this paragraph would exceed chunk size
            if current_length + para_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = "\n\n".join(current_chunk)
                chunk_meta = {
                    **metadata,
                    "chunk_index": len(chunks),
                    "chunk_strategy": "semantic"
                }

                chunks.append(Chunk(
                    content=chunk_text,
                    metadata=chunk_meta
                ))

                # Start new chunk with overlap
                # Keep last paragraph for context if it's not too long
                if current_chunk and len(current_chunk[-1]) < self.chunk_overlap:
                    current_chunk = [current_chunk[-1], para]
                    current_length = len(current_chunk[-1]) + para_length
                else:
                    current_chunk = [para]
                    current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length

        # Add remaining chunk
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            chunk_meta = {
                **metadata,
                "chunk_index": len(chunks),
                "chunk_strategy": "semantic"
            }

            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_meta
            ))

        return chunks

    def _chunk_recursive(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Recursive chunking - try separators in order

        Uses langchain-style recursive splitting
        """
        chunks = []
        self._recursive_split(text, chunks, metadata, 0)
        return chunks

    def _recursive_split(
        self,
        text: str,
        chunks: List[Chunk],
        metadata: Dict[str, Any],
        depth: int
    ) -> None:
        """Helper for recursive splitting"""
        if len(text) <= self.chunk_size:
            if text.strip():
                chunk_meta = {
                    **metadata,
                    "chunk_index": len(chunks),
                    "chunk_strategy": "recursive",
                    "split_depth": depth
                }
                chunks.append(Chunk(
                    content=text.strip(),
                    metadata=chunk_meta
                ))
            return

        # Try each separator in order
        for separator in self.separators:
            if separator and separator in text:
                splits = text.split(separator)

                # Reconstruct chunks with separator
                current = []
                current_len = 0

                for i, split in enumerate(splits):
                    split_len = len(split)

                    if current_len + split_len > self.chunk_size and current:
                        # Join and recurse
                        chunk_text = separator.join(current)
                        self._recursive_split(chunk_text, chunks, metadata, depth + 1)

                        # Start new with overlap
                        if self.chunk_overlap > 0 and current:
                            overlap_text = current[-1][-self.chunk_overlap:]
                            current = [overlap_text + split]
                            current_len = len(current[0])
                        else:
                            current = [split]
                            current_len = split_len
                    else:
                        current.append(split)
                        current_len += split_len + len(separator)

                # Handle remaining
                if current:
                    chunk_text = separator.join(current)
                    self._recursive_split(chunk_text, chunks, metadata, depth + 1)

                return

        # No separator found, split by character
        if text.strip():
            chunk_meta = {
                **metadata,
                "chunk_index": len(chunks),
                "chunk_strategy": "recursive",
                "split_depth": depth
            }
            chunks.append(Chunk(
                content=text[:self.chunk_size].strip(),
                metadata=chunk_meta
            ))

            # Continue with rest
            if len(text) > self.chunk_size:
                self._recursive_split(
                    text[self.chunk_size - self.chunk_overlap:],
                    chunks,
                    metadata,
                    depth + 1
                )
