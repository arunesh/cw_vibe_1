"""Code parsers for different languages."""

from .base import BaseParser
from .python_parser import PythonParser
from .registry import ParserRegistry, get_global_registry
from .typescript_parser import TypeScriptParser

__all__ = [
    "BaseParser",
    "PythonParser",
    "TypeScriptParser",
    "ParserRegistry",
    "get_global_registry",
]
