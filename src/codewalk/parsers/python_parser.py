"""Python code parser using tree-sitter."""

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tree_sitter_python
    from tree_sitter import Language, Parser as TSParser, Node
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

from codewalk.models import (
    FileMetadata,
    FileStructure,
    ImportDeclaration,
    Language as CodeLanguage,
    Symbol,
    SymbolType,
)

from .base import BaseParser


class PythonParser(BaseParser):
    """Parser for Python source files."""

    def __init__(self) -> None:
        """Initialize the Python parser."""
        if not TREE_SITTER_AVAILABLE:
            raise ImportError(
                "tree-sitter and tree-sitter-python are required. "
                "Install with: pip install tree-sitter tree-sitter-python"
            )

        # Initialize tree-sitter
        self.language = Language(tree_sitter_python.language())
        self.parser = TSParser(self.language)

    def can_parse(self, file_path: str) -> bool:
        """Check if this is a Python file."""
        return self._get_file_extension(file_path) == ".py"

    def get_language(self) -> CodeLanguage:
        """Get the language."""
        return CodeLanguage.PYTHON

    def parse(self, file_path: str, content: str) -> FileStructure:
        """Parse a Python file."""
        # Parse the code
        tree = self.parser.parse(bytes(content, "utf8"))
        root_node = tree.root_node

        # Extract metadata
        metadata = self._extract_metadata(file_path, content)

        # Extract symbols
        symbols = self._extract_symbols(root_node, content, file_path)

        # Extract imports
        imports = self._extract_imports(root_node, content)

        # Extract exports (what's defined at module level)
        exports = self._extract_exports(root_node, content)

        # Create simplified AST summary
        ast_summary = {
            "node_count": self._count_nodes(root_node),
            "max_depth": self._calculate_depth(root_node),
        }

        return FileStructure(
            metadata=metadata,
            symbols=symbols,
            imports=imports,
            exports=exports,
            ast_summary=ast_summary,
        )

    def _extract_metadata(self, file_path: str, content: str) -> FileMetadata:
        """Extract file metadata."""
        path_obj = Path(file_path)

        return FileMetadata(
            path=file_path,
            language=CodeLanguage.PYTHON,
            loc=self._count_lines(content),
            size_bytes=len(content.encode("utf8")),
            last_modified=datetime.fromtimestamp(path_obj.stat().st_mtime) if path_obj.exists() else datetime.now(),
            hash=self._calculate_hash(content),
        )

    def _extract_symbols(self, root_node: 'Node', content: str, file_path: str) -> List[Symbol]:
        """Extract symbols (functions, classes, methods) from the AST."""
        symbols: List[Symbol] = []

        def visit_node(node: 'Node', in_class: Optional[str] = None) -> None:
            if node.type == "function_definition":
                symbol = self._extract_function(node, content, file_path, in_class)
                if symbol:
                    symbols.append(symbol)

            elif node.type == "class_definition":
                class_symbol = self._extract_class(node, content, file_path)
                if class_symbol:
                    symbols.append(class_symbol)
                    # Visit methods in the class
                    for child in node.children:
                        if child.type == "block":
                            for stmt in child.children:
                                visit_node(stmt, class_symbol.name)

            # Recursively visit children for top-level constructs
            if in_class is None:
                for child in node.children:
                    visit_node(child, in_class)

        visit_node(root_node)
        return symbols

    def _extract_function(
        self,
        node: 'Node',
        content: str,
        file_path: str,
        in_class: Optional[str],
    ) -> Optional[Symbol]:
        """Extract a function or method symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Extract parameters
        parameters = []
        params_node = node.child_by_field_name("parameters")
        if params_node:
            for param in params_node.children:
                if param.type == "identifier":
                    param_name = content[param.start_byte:param.end_byte]
                    parameters.append({"name": param_name})

        # Extract docstring
        docstring = self._extract_docstring(node, content)

        # Extract decorators
        decorators = []
        for child in node.children:
            if child.type == "decorator":
                dec_text = content[child.start_byte:child.end_byte]
                decorators.append(dec_text)

        # Build signature
        signature = content[node.start_byte:node.end_byte].split("\n")[0]

        return Symbol(
            name=name,
            type=SymbolType.METHOD if in_class else SymbolType.FUNCTION,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
            docstring=docstring,
            parameters=parameters,
            decorators=decorators,
        )

    def _extract_class(self, node: 'Node', content: str, file_path: str) -> Optional[Symbol]:
        """Extract a class symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Extract docstring
        docstring = self._extract_docstring(node, content)

        # Extract base classes
        bases = []
        superclasses_node = node.child_by_field_name("superclasses")
        if superclasses_node:
            for arg in superclasses_node.children:
                if arg.type in ("identifier", "attribute"):
                    base_name = content[arg.start_byte:arg.end_byte]
                    bases.append(base_name)

        # Build signature
        signature = content[node.start_byte:node.end_byte].split("\n")[0]

        return Symbol(
            name=name,
            type=SymbolType.CLASS,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
            docstring=docstring,
            parameters=[{"name": base} for base in bases],  # Store base classes as parameters
        )

    def _extract_docstring(self, node: 'Node', content: str) -> Optional[str]:
        """Extract docstring from a function or class."""
        body_node = node.child_by_field_name("body")
        if not body_node:
            return None

        for child in body_node.children:
            if child.type == "expression_statement":
                for expr_child in child.children:
                    if expr_child.type == "string":
                        docstring = content[expr_child.start_byte:expr_child.end_byte]
                        # Remove quotes
                        return docstring.strip('"""').strip("'''").strip('"').strip("'").strip()

        return None

    def _extract_imports(self, root_node: 'Node', content: str) -> List[ImportDeclaration]:
        """Extract import declarations."""
        imports: List[ImportDeclaration] = []

        def visit_node(node: 'Node') -> None:
            if node.type == "import_statement":
                # import module
                for child in node.children:
                    if child.type == "dotted_name":
                        module = content[child.start_byte:child.end_byte]
                        imports.append(
                            ImportDeclaration(
                                source=module,
                                symbols=[],
                                is_external=not module.startswith("."),
                            )
                        )

            elif node.type == "import_from_statement":
                # from module import symbol
                module_node = node.child_by_field_name("module_name")
                if module_node:
                    module = content[module_node.start_byte:module_node.end_byte]
                    symbols = []

                    for child in node.children:
                        if child.type == "dotted_name" or child.type == "identifier":
                            if child != module_node:
                                symbol = content[child.start_byte:child.end_byte]
                                symbols.append(symbol)

                    imports.append(
                        ImportDeclaration(
                            source=module,
                            symbols=symbols,
                            is_external=not module.startswith("."),
                        )
                    )

            for child in node.children:
                visit_node(child)

        visit_node(root_node)
        return imports

    def _extract_exports(self, root_node: 'Node', content: str) -> List[str]:
        """Extract module-level exports."""
        exports: List[str] = []

        # Look for __all__ definition
        def visit_node(node: 'Node') -> None:
            if node.type == "assignment":
                # Check if this is __all__ = [...]
                left_node = node.child_by_field_name("left")
                if left_node and content[left_node.start_byte:left_node.end_byte] == "__all__":
                    right_node = node.child_by_field_name("right")
                    if right_node and right_node.type == "list":
                        for child in right_node.children:
                            if child.type == "string":
                                export = content[child.start_byte:child.end_byte].strip('"').strip("'")
                                exports.append(export)

            for child in node.children:
                visit_node(child)

        visit_node(root_node)

        # If no __all__, consider top-level classes and functions as exports
        if not exports:
            for child in root_node.children:
                if child.type == "function_definition":
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        name = content[name_node.start_byte:name_node.end_byte]
                        if not name.startswith("_"):
                            exports.append(name)
                elif child.type == "class_definition":
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        name = content[name_node.start_byte:name_node.end_byte]
                        if not name.startswith("_"):
                            exports.append(name)

        return exports

    def _count_nodes(self, node: 'Node') -> int:
        """Count total nodes in the AST."""
        count = 1
        for child in node.children:
            count += self._count_nodes(child)
        return count

    def _calculate_depth(self, node: 'Node', current_depth: int = 0) -> int:
        """Calculate maximum depth of the AST."""
        if not node.children:
            return current_depth

        max_child_depth = current_depth
        for child in node.children:
            child_depth = self._calculate_depth(child, current_depth + 1)
            max_child_depth = max(max_child_depth, child_depth)

        return max_child_depth
