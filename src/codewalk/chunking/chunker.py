"""Intelligent code chunking for retrieval."""

import hashlib
import uuid
from typing import Dict, List, Optional, Set

from codewalk.models import (
    ChunkType,
    CodeChunk,
    FileStructure,
    HierarchyLevel,
    ModuleArchitecture,
    SemanticSummary,
    SystemArchitecture,
)


class IntelligentChunker:
    """Creates intelligent chunks from code for embedding and retrieval."""

    def __init__(
        self,
        small_file_threshold: int = 500,
        overlap_percentage: float = 0.2,
    ):
        """
        Initialize the chunker.

        Args:
            small_file_threshold: Files smaller than this (LOC) are chunked as whole files
            overlap_percentage: Percentage of overlap between adjacent chunks
        """
        self.small_file_threshold = small_file_threshold
        self.overlap_percentage = overlap_percentage

    def create_chunks(
        self,
        file_structures: Dict[str, FileStructure],
        semantic_summaries: Dict[str, SemanticSummary],
        modules: List[ModuleArchitecture],
        system: Optional[SystemArchitecture] = None,
        code_contents: Optional[Dict[str, str]] = None,
    ) -> List[CodeChunk]:
        """
        Create chunks from all levels of code analysis.

        Args:
            file_structures: File-level structures
            semantic_summaries: Semantic summaries
            modules: Module architectures
            system: System architecture
            code_contents: Optional map of file_path -> code content

        Returns:
            List of CodeChunk instances
        """
        chunks: List[CodeChunk] = []

        # Level 1-2: File and symbol level chunks
        for file_path, file_struct in file_structures.items():
            semantic = semantic_summaries.get(file_path)
            code_content = code_contents.get(file_path) if code_contents else None

            file_chunks = self._create_file_chunks(
                file_struct,
                semantic,
                code_content,
            )
            chunks.extend(file_chunks)

        # Level 3: Module level chunks
        for module in modules:
            module_chunk = self._create_module_chunk(module)
            chunks.append(module_chunk)

        # Level 4: System level chunk
        if system:
            system_chunk = self._create_system_chunk(system)
            chunks.append(system_chunk)

        # Add bidirectional links
        self._add_chunk_relationships(chunks)

        return chunks

    def _create_file_chunks(
        self,
        file_struct: FileStructure,
        semantic: Optional[SemanticSummary],
        code_content: Optional[str],
    ) -> List[CodeChunk]:
        """Create chunks for a file."""
        chunks: List[CodeChunk] = []

        # For small files, create a single chunk
        if file_struct.metadata.loc < self.small_file_threshold:
            chunk = self._create_whole_file_chunk(file_struct, semantic, code_content)
            chunks.append(chunk)
        else:
            # For large files, create symbol-level chunks
            symbol_chunks = self._create_symbol_chunks(
                file_struct,
                semantic,
                code_content,
            )
            chunks.extend(symbol_chunks)

        return chunks

    def _create_whole_file_chunk(
        self,
        file_struct: FileStructure,
        semantic: Optional[SemanticSummary],
        code_content: Optional[str],
    ) -> CodeChunk:
        """Create a chunk for an entire file."""
        chunk_id = self._generate_chunk_id(file_struct.metadata.path, "file")

        # Prepare content
        content = code_content if code_content else ""
        if len(content) > 5000:  # Truncate very long files
            content = content[:5000] + "\n... (truncated)"

        # Prepare summary
        summary = ""
        if semantic:
            summary = semantic.summary
        else:
            summary = f"File with {len(file_struct.symbols)} symbols"

        # Extract tags
        tags = [file_struct.metadata.language.value]
        if semantic:
            tags.extend(semantic.patterns[:5])

        # Extract symbols
        symbols = [s.name for s in file_struct.symbols[:20]]

        # Extract dependencies
        dependencies = [imp.source for imp in file_struct.imports[:15]]

        return CodeChunk(
            id=chunk_id,
            type=ChunkType.FILE,
            level=HierarchyLevel.SEMANTIC,
            content=content,
            summary=summary,
            metadata={
                "loc": file_struct.metadata.loc,
                "language": file_struct.metadata.language.value,
                "num_symbols": len(file_struct.symbols),
                "num_imports": len(file_struct.imports),
            },
            tags=tags,
            path=file_struct.metadata.path,
            symbols=symbols,
            dependencies=dependencies,
        )

    def _create_symbol_chunks(
        self,
        file_struct: FileStructure,
        semantic: Optional[SemanticSummary],
        code_content: Optional[str],
    ) -> List[CodeChunk]:
        """Create chunks for individual symbols in a large file."""
        chunks: List[CodeChunk] = []

        for symbol in file_struct.symbols:
            chunk_id = self._generate_chunk_id(
                file_struct.metadata.path,
                f"symbol_{symbol.name}",
            )

            # Extract code for this symbol
            symbol_code = ""
            if code_content:
                lines = code_content.split("\n")
                start = max(0, symbol.line_start - 1)
                end = min(len(lines), symbol.line_end)
                symbol_code = "\n".join(lines[start:end])

                # Add surrounding context (overlap)
                overlap_lines = int(self.overlap_percentage * (end - start))
                context_start = max(0, start - overlap_lines)
                context_end = min(len(lines), end + overlap_lines)
                context = "\n".join(lines[context_start:context_end])
            else:
                context = symbol_code

            # Create summary
            summary = f"{symbol.type.value} {symbol.name}"
            if symbol.docstring:
                summary += f": {symbol.docstring[:200]}"
            elif symbol.signature:
                summary += f" - {symbol.signature[:200]}"

            # Tags
            tags = [
                file_struct.metadata.language.value,
                symbol.type.value,
            ]
            tags.extend(symbol.modifiers)

            chunks.append(
                CodeChunk(
                    id=chunk_id,
                    type=ChunkType.SYMBOL,
                    level=HierarchyLevel.SYNTACTIC,
                    content=context,
                    summary=summary,
                    metadata={
                        "symbol_type": symbol.type.value,
                        "line_start": symbol.line_start,
                        "line_end": symbol.line_end,
                        "file": file_struct.metadata.path,
                    },
                    tags=tags,
                    path=file_struct.metadata.path,
                    symbols=[symbol.name],
                    dependencies=[],
                )
            )

        return chunks

    def _create_module_chunk(self, module: ModuleArchitecture) -> CodeChunk:
        """Create a chunk for a module."""
        chunk_id = self._generate_chunk_id(module.path, "module")

        # Create comprehensive summary
        summary = f"Module: {module.name}\n\n"
        summary += f"Purpose: {module.summary}\n\n"
        summary += f"Architecture: {module.architecture_pattern}\n\n"
        summary += f"Files: {len(module.files)}\n"
        summary += f"Public API: {len(module.public_api)} exports"

        # Create detailed content
        content = summary + "\n\n"
        content += f"Internal Structure:\n{module.internal_structure}\n\n"
        content += f"Data Flow:\n{module.data_flow}\n\n"
        if module.public_api:
            content += "Public API:\n"
            for api in module.public_api[:20]:
                content += f"  - {api}\n"

        return CodeChunk(
            id=chunk_id,
            type=ChunkType.MODULE,
            level=HierarchyLevel.MODULE,
            content=content,
            summary=summary,
            metadata={
                "num_files": len(module.files),
                "architecture_pattern": module.architecture_pattern,
            },
            tags=[module.name, "module"],
            path=module.path,
            symbols=module.public_api[:50],
            dependencies=list(module.dependencies.keys()),
        )

    def _create_system_chunk(self, system: SystemArchitecture) -> CodeChunk:
        """Create a chunk for system architecture."""
        chunk_id = self._generate_chunk_id(system.project_name, "system")

        # Create summary
        summary = f"System: {system.project_name}\n\n"
        summary += f"Architecture: {system.architectural_style}\n\n"
        summary += f"Modules: {len(system.modules)}\n"

        # Create content
        content = summary + "\n\n"
        content += f"Summary:\n{system.summary}\n\n"

        if system.tech_stack:
            content += "Tech Stack:\n"
            for category, items in system.tech_stack.items():
                content += f"  {category}: {', '.join(items)}\n"
            content += "\n"

        if system.data_stores:
            content += f"Data Stores: {', '.join(system.data_stores)}\n\n"

        if system.communication_patterns:
            content += "Communication Patterns:\n"
            for pattern in system.communication_patterns:
                content += f"  - {pattern}\n"

        return CodeChunk(
            id=chunk_id,
            type=ChunkType.SYSTEM,
            level=HierarchyLevel.SYSTEM,
            content=content,
            summary=summary,
            metadata={
                "num_modules": len(system.modules),
                "architectural_style": system.architectural_style,
            },
            tags=[system.project_name, "system", system.architectural_style],
            path=system.project_name,
            symbols=[],
            dependencies=system.data_stores + system.external_services,
        )

    def _add_chunk_relationships(self, chunks: List[CodeChunk]) -> None:
        """Add bidirectional relationships between chunks."""
        # Create index by path for quick lookup
        chunks_by_path: Dict[str, List[CodeChunk]] = {}
        for chunk in chunks:
            if chunk.path not in chunks_by_path:
                chunks_by_path[chunk.path] = []
            chunks_by_path[chunk.path].append(chunk)

        # Add relationships
        for chunk in chunks:
            related_ids: Set[str] = set()

            # Symbol chunks relate to their file chunk
            if chunk.type == ChunkType.SYMBOL:
                file_path = chunk.metadata.get("file", chunk.path)
                file_chunks = chunks_by_path.get(file_path, [])
                for fc in file_chunks:
                    if fc.type == ChunkType.FILE and fc.id != chunk.id:
                        related_ids.add(fc.id)

            # File chunks relate to their module chunk
            elif chunk.type == ChunkType.FILE:
                # Find module containing this file
                for other in chunks:
                    if other.type == ChunkType.MODULE:
                        # Check if file path is in module path
                        if chunk.path.startswith(other.path):
                            related_ids.add(other.id)

            # Module chunks relate to system chunk
            elif chunk.type == ChunkType.MODULE:
                for other in chunks:
                    if other.type == ChunkType.SYSTEM:
                        related_ids.add(other.id)

            chunk.related_chunk_ids = list(related_ids)

    def _generate_chunk_id(self, path: str, suffix: str) -> str:
        """Generate a unique chunk ID."""
        content = f"{path}_{suffix}"
        hash_value = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"chunk_{hash_value}_{suffix}"
