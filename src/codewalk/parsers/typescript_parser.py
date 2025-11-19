"""TypeScript/JavaScript code parser using tree-sitter."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tree_sitter_typescript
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


class TypeScriptParser(BaseParser):
    """Parser for TypeScript and JavaScript source files."""

    def __init__(self) -> None:
        """Initialize the TypeScript parser."""
        if not TREE_SITTER_AVAILABLE:
            raise ImportError(
                "tree-sitter and tree-sitter-typescript are required. "
                "Install with: pip install tree-sitter tree-sitter-typescript"
            )

        # Initialize tree-sitter for TypeScript
        self.ts_language = Language(tree_sitter_typescript.language_typescript())
        self.tsx_language = Language(tree_sitter_typescript.language_tsx())
        self.ts_parser = TSParser(self.ts_language)
        self.tsx_parser = TSParser(self.tsx_language)

    def can_parse(self, file_path: str) -> bool:
        """Check if this is a TypeScript or JavaScript file."""
        ext = self._get_file_extension(file_path)
        return ext in [".ts", ".tsx", ".js", ".jsx"]

    def get_language(self) -> CodeLanguage:
        """Get the language."""
        return CodeLanguage.TYPESCRIPT

    def parse(self, file_path: str, content: str) -> FileStructure:
        """Parse a TypeScript/JavaScript file."""
        # Choose parser based on extension
        ext = self._get_file_extension(file_path)
        parser = self.tsx_parser if ext in [".tsx", ".jsx"] else self.ts_parser

        # Parse the code
        tree = parser.parse(bytes(content, "utf8"))
        root_node = tree.root_node

        # Extract metadata
        metadata = self._extract_metadata(file_path, content)

        # Extract symbols
        symbols = self._extract_symbols(root_node, content, file_path)

        # Extract imports
        imports = self._extract_imports(root_node, content)

        # Extract exports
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
        ext = self._get_file_extension(file_path)

        # Determine language
        if ext in [".ts", ".tsx"]:
            language = CodeLanguage.TYPESCRIPT
        else:
            language = CodeLanguage.JAVASCRIPT

        return FileMetadata(
            path=file_path,
            language=language,
            loc=self._count_lines(content),
            size_bytes=len(content.encode("utf8")),
            last_modified=datetime.fromtimestamp(path_obj.stat().st_mtime) if path_obj.exists() else datetime.now(),
            hash=self._calculate_hash(content),
        )

    def _extract_symbols(self, root_node: 'Node', content: str, file_path: str) -> List[Symbol]:
        """Extract symbols from the AST."""
        symbols: List[Symbol] = []

        def visit_node(node: 'Node', in_class: Optional[str] = None) -> None:
            if node.type in ["function_declaration", "function", "arrow_function"]:
                symbol = self._extract_function(node, content, file_path, in_class)
                if symbol:
                    symbols.append(symbol)

            elif node.type == "method_definition":
                symbol = self._extract_method(node, content, file_path, in_class)
                if symbol:
                    symbols.append(symbol)

            elif node.type == "class_declaration":
                class_symbol = self._extract_class(node, content, file_path)
                if class_symbol:
                    symbols.append(class_symbol)
                    # Visit methods in the class
                    for child in node.children:
                        if child.type == "class_body":
                            for member in child.children:
                                visit_node(member, class_symbol.name)

            elif node.type == "interface_declaration":
                interface_symbol = self._extract_interface(node, content, file_path)
                if interface_symbol:
                    symbols.append(interface_symbol)

            elif node.type == "type_alias_declaration":
                type_symbol = self._extract_type_alias(node, content, file_path)
                if type_symbol:
                    symbols.append(type_symbol)

            # Recursively visit children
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
        """Extract a function symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            # For arrow functions assigned to variables
            parent = node.parent
            if parent and parent.type == "variable_declarator":
                name_node = parent.child_by_field_name("name")

        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Extract parameters
        parameters = self._extract_parameters(node, content)

        # Extract return type
        return_type = None
        type_node = node.child_by_field_name("return_type")
        if type_node:
            return_type = content[type_node.start_byte:type_node.end_byte]

        # Build signature
        signature = content[node.start_byte:min(node.start_byte + 200, node.end_byte)]
        if "\n" in signature:
            signature = signature.split("\n")[0] + "..."

        return Symbol(
            name=name,
            type=SymbolType.METHOD if in_class else SymbolType.FUNCTION,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
            parameters=parameters,
            return_type=return_type,
        )

    def _extract_method(
        self,
        node: 'Node',
        content: str,
        file_path: str,
        in_class: Optional[str],
    ) -> Optional[Symbol]:
        """Extract a method symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Extract parameters
        parameters = self._extract_parameters(node, content)

        # Extract return type
        return_type = None
        type_node = node.child_by_field_name("return_type")
        if type_node:
            return_type = content[type_node.start_byte:type_node.end_byte]

        # Check modifiers
        modifiers = []
        for child in node.children:
            if child.type in ["public", "private", "protected", "static", "async"]:
                modifiers.append(content[child.start_byte:child.end_byte])

        # Build signature
        signature = content[node.start_byte:min(node.start_byte + 200, node.end_byte)]
        if "\n" in signature:
            signature = signature.split("\n")[0] + "..."

        return Symbol(
            name=name,
            type=SymbolType.METHOD,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
            parameters=parameters,
            return_type=return_type,
            modifiers=modifiers,
        )

    def _extract_class(self, node: 'Node', content: str, file_path: str) -> Optional[Symbol]:
        """Extract a class symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Extract heritage (extends, implements)
        heritage = []
        heritage_node = node.child_by_field_name("heritage")
        if heritage_node:
            heritage_text = content[heritage_node.start_byte:heritage_node.end_byte]
            heritage.append(heritage_text)

        # Build signature
        signature = content[node.start_byte:min(node.start_byte + 200, node.end_byte)]
        if "\n" in signature:
            signature = signature.split("\n")[0] + "..."

        return Symbol(
            name=name,
            type=SymbolType.CLASS,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
            parameters=[{"name": h} for h in heritage],
        )

    def _extract_interface(self, node: 'Node', content: str, file_path: str) -> Optional[Symbol]:
        """Extract an interface symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Build signature
        signature = content[node.start_byte:min(node.start_byte + 200, node.end_byte)]
        if "\n" in signature:
            signature = signature.split("\n")[0] + "..."

        return Symbol(
            name=name,
            type=SymbolType.INTERFACE,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
        )

    def _extract_type_alias(self, node: 'Node', content: str, file_path: str) -> Optional[Symbol]:
        """Extract a type alias symbol."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = content[name_node.start_byte:name_node.end_byte]

        # Build signature
        signature = content[node.start_byte:min(node.start_byte + 200, node.end_byte)]
        if "\n" in signature:
            signature = signature.split("\n")[0] + "..."

        return Symbol(
            name=name,
            type=SymbolType.TYPE_ALIAS,
            file_path=file_path,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            signature=signature,
        )

    def _extract_parameters(self, node: 'Node', content: str) -> List[Dict[str, Any]]:
        """Extract function/method parameters."""
        parameters: List[Dict[str, Any]] = []

        params_node = node.child_by_field_name("parameters")
        if not params_node:
            return parameters

        for child in params_node.children:
            if child.type in ["required_parameter", "optional_parameter"]:
                param_name_node = child.child_by_field_name("pattern")
                if not param_name_node:
                    param_name_node = child.children[0] if child.children else None

                if param_name_node:
                    param_name = content[param_name_node.start_byte:param_name_node.end_byte]

                    # Extract type annotation
                    type_node = child.child_by_field_name("type")
                    param_type = None
                    if type_node:
                        param_type = content[type_node.start_byte:type_node.end_byte]

                    parameters.append({
                        "name": param_name,
                        "type": param_type,
                        "optional": child.type == "optional_parameter",
                    })

        return parameters

    def _extract_imports(self, root_node: 'Node', content: str) -> List[ImportDeclaration]:
        """Extract import declarations."""
        imports: List[ImportDeclaration] = []

        def visit_node(node: 'Node') -> None:
            if node.type == "import_statement":
                # import { symbol } from "module"
                source_node = node.child_by_field_name("source")
                if source_node:
                    source = content[source_node.start_byte:source_node.end_byte].strip('"').strip("'")
                    symbols = []

                    # Extract imported symbols
                    for child in node.children:
                        if child.type == "import_clause":
                            for clause_child in child.children:
                                if clause_child.type == "named_imports":
                                    for import_spec in clause_child.children:
                                        if import_spec.type == "import_specifier":
                                            name_node = import_spec.child_by_field_name("name")
                                            if name_node:
                                                symbol = content[name_node.start_byte:name_node.end_byte]
                                                symbols.append(symbol)

                    imports.append(
                        ImportDeclaration(
                            source=source,
                            symbols=symbols,
                            is_external=not source.startswith("."),
                        )
                    )

            for child in node.children:
                visit_node(child)

        visit_node(root_node)
        return imports

    def _extract_exports(self, root_node: 'Node', content: str) -> List[str]:
        """Extract exported symbols."""
        exports: List[str] = []

        def visit_node(node: 'Node') -> None:
            if node.type == "export_statement":
                # export { symbol }
                for child in node.children:
                    if child.type in ["function_declaration", "class_declaration"]:
                        name_node = child.child_by_field_name("name")
                        if name_node:
                            name = content[name_node.start_byte:name_node.end_byte]
                            exports.append(name)

            for child in node.children:
                visit_node(child)

        visit_node(root_node)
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
