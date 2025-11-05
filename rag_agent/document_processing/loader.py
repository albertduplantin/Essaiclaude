"""
Document loader for various file formats
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import pypdf
from docx import Document as DocxDocument

from rag_agent.utils.exceptions import DocumentProcessingError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedDocument:
    """Container for loaded document"""
    content: str
    metadata: Dict[str, Any]
    source: str


class DocumentLoader:
    """
    Multi-format document loader

    Supports: PDF, TXT, DOCX
    """

    def __init__(self):
        """Initialize document loader"""
        self.supported_extensions = {'.pdf', '.txt', '.docx', '.doc'}

    def load(self, file_path: str, **kwargs) -> LoadedDocument:
        """
        Load a document from file

        Args:
            file_path: Path to document
            **kwargs: Additional loader parameters

        Returns:
            LoadedDocument with content and metadata
        """
        path = Path(file_path)

        if not path.exists():
            raise DocumentProcessingError(f"File not found: {file_path}")

        if not path.is_file():
            raise DocumentProcessingError(f"Path is not a file: {file_path}")

        extension = path.suffix.lower()

        if extension not in self.supported_extensions:
            raise DocumentProcessingError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {self.supported_extensions}"
            )

        logger.info(f"Loading document: {file_path}")

        try:
            if extension == '.pdf':
                content = self._load_pdf(path, **kwargs)
            elif extension == '.txt':
                content = self._load_txt(path, **kwargs)
            elif extension in {'.docx', '.doc'}:
                content = self._load_docx(path, **kwargs)
            else:
                raise DocumentProcessingError(f"Unsupported extension: {extension}")

            metadata = {
                'file_name': path.name,
                'file_path': str(path.absolute()),
                'file_type': extension[1:],
                'file_size': path.stat().st_size,
            }

            logger.info(
                f"Loaded document: {path.name}, "
                f"length: {len(content)} chars"
            )

            return LoadedDocument(
                content=content,
                metadata=metadata,
                source=str(path.absolute())
            )

        except Exception as e:
            logger.error(f"Failed to load document: {e}")
            raise DocumentProcessingError(f"Document loading failed: {e}")

    def load_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        **kwargs
    ) -> List[LoadedDocument]:
        """
        Load all supported documents from a directory

        Args:
            directory_path: Path to directory
            recursive: Whether to search recursively
            **kwargs: Additional loader parameters

        Returns:
            List of loaded documents
        """
        path = Path(directory_path)

        if not path.exists():
            raise DocumentProcessingError(f"Directory not found: {directory_path}")

        if not path.is_dir():
            raise DocumentProcessingError(f"Path is not a directory: {directory_path}")

        logger.info(f"Loading documents from: {directory_path}")

        documents = []
        pattern = "**/*" if recursive else "*"

        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    doc = self.load(str(file_path), **kwargs)
                    documents.append(doc)
                except Exception as e:
                    logger.warning(f"Skipping {file_path}: {e}")
                    continue

        logger.info(f"Loaded {len(documents)} documents from directory")
        return documents

    def _load_pdf(self, path: Path, **kwargs) -> str:
        """Load PDF file"""
        try:
            reader = pypdf.PdfReader(str(path))
            text_parts = []

            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text.strip():
                    text_parts.append(text)

            content = "\n\n".join(text_parts)

            if not content.strip():
                raise DocumentProcessingError("PDF contains no extractable text")

            return content

        except Exception as e:
            raise DocumentProcessingError(f"PDF loading error: {e}")

    def _load_txt(self, path: Path, encoding: str = 'utf-8', **kwargs) -> str:
        """Load text file"""
        try:
            # Try UTF-8 first, fall back to other encodings
            encodings_to_try = [encoding, 'utf-8', 'latin-1', 'cp1252']

            for enc in encodings_to_try:
                try:
                    with open(path, 'r', encoding=enc) as f:
                        content = f.read()
                    return content
                except UnicodeDecodeError:
                    continue

            raise DocumentProcessingError("Could not decode text file with any encoding")

        except Exception as e:
            raise DocumentProcessingError(f"Text loading error: {e}")

    def _load_docx(self, path: Path, **kwargs) -> str:
        """Load DOCX file"""
        try:
            doc = DocxDocument(str(path))
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            content = "\n\n".join(paragraphs)

            if not content.strip():
                raise DocumentProcessingError("DOCX contains no text")

            return content

        except Exception as e:
            raise DocumentProcessingError(f"DOCX loading error: {e}")

    def is_supported(self, file_path: str) -> bool:
        """
        Check if file format is supported

        Args:
            file_path: Path to file

        Returns:
            True if supported
        """
        return Path(file_path).suffix.lower() in self.supported_extensions
