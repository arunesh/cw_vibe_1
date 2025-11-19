"""Parser registry for automatic parser selection."""

from pathlib import Path
from typing import Dict, List, Optional

from codewalk.models import FileStructure

from .base import BaseParser
from .python_parser import PythonParser
from .typescript_parser import TypeScriptParser


class ParserRegistry:
    """Registry for code parsers."""

    def __init__(self) -> None:
        """Initialize the parser registry."""
        self.parsers: List[BaseParser] = []
        self._register_default_parsers()

    def _register_default_parsers(self) -> None:
        """Register default parsers."""
        try:
            self.register(PythonParser())
        except ImportError:
            pass  # Python parser not available

        try:
            self.register(TypeScriptParser())
        except ImportError:
            pass  # TypeScript parser not available

    def register(self, parser: BaseParser) -> None:
        """
        Register a new parser.

        Args:
            parser: Parser instance to register
        """
        self.parsers.append(parser)

    def get_parser(self, file_path: str) -> Optional[BaseParser]:
        """
        Get the appropriate parser for a file.

        Args:
            file_path: Path to the file

        Returns:
            Parser instance or None if no parser can handle the file
        """
        for parser in self.parsers:
            if parser.can_parse(file_path):
                return parser
        return None

    def parse_file(self, file_path: str) -> Optional[FileStructure]:
        """
        Parse a file using the appropriate parser.

        Args:
            file_path: Path to the file

        Returns:
            FileStructure or None if the file cannot be parsed
        """
        parser = self.get_parser(file_path)
        if not parser:
            return None

        # Read file content
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return parser.parse(file_path, content)

    def can_parse(self, file_path: str) -> bool:
        """
        Check if any parser can handle this file.

        Args:
            file_path: Path to the file

        Returns:
            True if a parser can handle this file
        """
        return self.get_parser(file_path) is not None

    def get_supported_extensions(self) -> List[str]:
        """
        Get list of supported file extensions.

        Returns:
            List of file extensions (e.g., ['.py', '.ts', '.js'])
        """
        # This is a simple implementation that checks common extensions
        extensions = []
        test_files = [
            "test.py",
            "test.ts",
            "test.tsx",
            "test.js",
            "test.jsx",
            "test.java",
            "test.cpp",
            "test.go",
            "test.rs",
            "test.rb",
            "test.php",
            "test.cs",
        ]

        for test_file in test_files:
            if self.can_parse(test_file):
                ext = Path(test_file).suffix
                if ext not in extensions:
                    extensions.append(ext)

        return extensions


# Global parser registry instance
_global_registry: Optional[ParserRegistry] = None


def get_global_registry() -> ParserRegistry:
    """Get the global parser registry instance."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ParserRegistry()
    return _global_registry
