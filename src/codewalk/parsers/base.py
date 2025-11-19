"""Base parser interface."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from codewalk.models import FileStructure, Language


class BaseParser(ABC):
    """Abstract base class for code parsers."""

    @abstractmethod
    def can_parse(self, file_path: str) -> bool:
        """
        Check if this parser can handle the given file.

        Args:
            file_path: Path to the file

        Returns:
            True if this parser can handle the file
        """
        pass

    @abstractmethod
    def parse(self, file_path: str, content: str) -> FileStructure:
        """
        Parse a source file and extract its structure.

        Args:
            file_path: Path to the file
            content: File content

        Returns:
            FileStructure with extracted information
        """
        pass

    @abstractmethod
    def get_language(self) -> Language:
        """
        Get the language this parser handles.

        Returns:
            Language enum value
        """
        pass

    def _get_file_extension(self, file_path: str) -> str:
        """Get the file extension."""
        return Path(file_path).suffix.lower()

    def _count_lines(self, content: str) -> int:
        """Count non-empty lines of code."""
        lines = content.split("\n")
        return sum(1 for line in lines if line.strip())

    def _calculate_hash(self, content: str) -> str:
        """Calculate content hash."""
        import hashlib
        return hashlib.sha256(content.encode()).hexdigest()
