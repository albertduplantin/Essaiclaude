"""
Text preprocessing utilities
"""

import re
from typing import Optional

from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class TextPreprocessor:
    """
    Text preprocessing for cleaner chunks

    Handles:
    - Whitespace normalization
    - Special character cleaning
    - Line break normalization
    """

    def __init__(
        self,
        normalize_whitespace: bool = True,
        remove_extra_newlines: bool = True,
        strip_urls: bool = False,
        lowercase: bool = False
    ):
        """
        Initialize preprocessor

        Args:
            normalize_whitespace: Normalize whitespace
            remove_extra_newlines: Remove extra blank lines
            strip_urls: Remove URLs from text
            lowercase: Convert to lowercase
        """
        self.normalize_whitespace = normalize_whitespace
        self.remove_extra_newlines = remove_extra_newlines
        self.strip_urls = strip_urls
        self.lowercase = lowercase

    def preprocess(self, text: str) -> str:
        """
        Preprocess text

        Args:
            text: Input text

        Returns:
            Preprocessed text
        """
        if not text:
            return ""

        processed = text

        # Remove URLs if requested
        if self.strip_urls:
            processed = self._remove_urls(processed)

        # Normalize whitespace
        if self.normalize_whitespace:
            processed = self._normalize_whitespace(processed)

        # Remove extra newlines
        if self.remove_extra_newlines:
            processed = self._remove_extra_newlines(processed)

        # Lowercase
        if self.lowercase:
            processed = processed.lower()

        # Final cleanup
        processed = processed.strip()

        logger.debug(f"Preprocessed text: {len(text)} -> {len(processed)} chars")

        return processed

    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text"""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.sub(url_pattern, '', text)

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace (tabs, spaces)"""
        # Replace tabs with spaces
        text = text.replace('\t', ' ')

        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)

        return text

    def _remove_extra_newlines(self, text: str) -> str:
        """Remove extra blank lines"""
        # Replace 3+ newlines with 2 newlines
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text

    def clean_chunk(self, chunk: str) -> str:
        """
        Clean a text chunk for embedding

        Args:
            chunk: Text chunk

        Returns:
            Cleaned chunk
        """
        # Remove leading/trailing whitespace
        chunk = chunk.strip()

        # Remove very short chunks (likely noise)
        if len(chunk) < 10:
            return ""

        return chunk
