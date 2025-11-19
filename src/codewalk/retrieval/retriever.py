"""Context retrieval system."""

from typing import Any, Dict, List, Optional

from codewalk.models import CodeChunk, HierarchyLevel, QueryType
from codewalk.storage import VectorStore


class ContextRetriever:
    """Retrieves relevant context for queries using multiple strategies."""

    def __init__(self, vector_store: VectorStore):
        """
        Initialize the context retriever.

        Args:
            vector_store: Vector store for semantic search
        """
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        query_type: Optional[QueryType] = None,
        top_k: int = 10,
    ) -> List[CodeChunk]:
        """
        Retrieve relevant context for a query.

        Args:
            query: The search query
            query_type: Optional query type to guide retrieval
            top_k: Number of results to return

        Returns:
            List of relevant CodeChunks
        """
        # Determine retrieval strategy based on query type
        if query_type == QueryType.ARCHITECTURAL:
            return self._retrieve_architectural(query, top_k)
        elif query_type == QueryType.DEPENDENCY:
            return self._retrieve_dependency(query, top_k)
        elif query_type == QueryType.CODE_ANALYSIS:
            return self._retrieve_code_analysis(query, top_k)
        else:
            return self._retrieve_general(query, top_k)

    def _retrieve_architectural(self, query: str, top_k: int) -> List[CodeChunk]:
        """Retrieve context for architectural queries."""
        # Focus on higher-level chunks (modules and system)
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            filters={"level": [HierarchyLevel.MODULE.value, HierarchyLevel.SYSTEM.value]},
        )

        chunks = [chunk for chunk, score in results]

        # If not enough results, broaden search
        if len(chunks) < top_k:
            additional = self.vector_store.search(
                query=query,
                top_k=top_k - len(chunks),
                filters={"level": [HierarchyLevel.SEMANTIC.value]},
            )
            chunks.extend([chunk for chunk, score in additional])

        return chunks[:top_k]

    def _retrieve_dependency(self, query: str, top_k: int) -> List[CodeChunk]:
        """Retrieve context for dependency queries."""
        # Search for relevant chunks
        results = self.vector_store.search(
            query=query,
            top_k=top_k * 2,  # Get more results initially
        )

        chunks = [chunk for chunk, score in results]

        # Expand with related chunks (dependencies and dependents)
        expanded_chunks = self._expand_with_related(chunks, max_expansion=5)

        return expanded_chunks[:top_k]

    def _retrieve_code_analysis(self, query: str, top_k: int) -> List[CodeChunk]:
        """Retrieve context for code analysis queries."""
        # Focus on file and symbol level chunks
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            filters={"level": [HierarchyLevel.SYNTACTIC.value, HierarchyLevel.SEMANTIC.value]},
        )

        return [chunk for chunk, score in results]

    def _retrieve_general(self, query: str, top_k: int) -> List[CodeChunk]:
        """General retrieval strategy."""
        # Multi-level retrieval
        results_by_level = {}

        # Get some results from each level
        for level in [HierarchyLevel.SYSTEM, HierarchyLevel.MODULE, HierarchyLevel.SEMANTIC, HierarchyLevel.SYNTACTIC]:
            results = self.vector_store.search(
                query=query,
                top_k=max(2, top_k // 4),
                filters={"level": [level.value]},
            )
            results_by_level[level] = [chunk for chunk, score in results]

        # Combine and re-rank
        all_chunks = []
        for level_chunks in results_by_level.values():
            all_chunks.extend(level_chunks)

        # Remove duplicates while preserving order
        seen = set()
        unique_chunks = []
        for chunk in all_chunks:
            if chunk.id not in seen:
                seen.add(chunk.id)
                unique_chunks.append(chunk)

        return unique_chunks[:top_k]

    def _expand_with_related(
        self,
        chunks: List[CodeChunk],
        max_expansion: int = 5,
    ) -> List[CodeChunk]:
        """
        Expand chunks with related chunks.

        Args:
            chunks: Initial chunks
            max_expansion: Maximum number of related chunks to add per chunk

        Returns:
            Expanded list of chunks
        """
        expanded = list(chunks)
        seen_ids = {chunk.id for chunk in chunks}

        for chunk in chunks:
            added = 0
            for related_id in chunk.related_chunk_ids:
                if added >= max_expansion:
                    break

                if related_id not in seen_ids:
                    related_chunk = self.vector_store.get_chunk(related_id)
                    if related_chunk:
                        expanded.append(related_chunk)
                        seen_ids.add(related_id)
                        added += 1

        return expanded

    def retrieve_by_symbol(self, symbol_name: str, top_k: int = 5) -> List[CodeChunk]:
        """
        Retrieve chunks containing a specific symbol.

        Args:
            symbol_name: Name of the symbol to search for
            top_k: Maximum number of results

        Returns:
            List of chunks containing the symbol
        """
        # Search with symbol name
        results = self.vector_store.search(
            query=symbol_name,
            top_k=top_k,
        )

        # Filter to only chunks that actually contain the symbol
        matching_chunks = []
        for chunk, score in results:
            if symbol_name in chunk.symbols:
                matching_chunks.append(chunk)

        return matching_chunks

    def retrieve_by_path(self, path: str) -> List[CodeChunk]:
        """
        Retrieve all chunks for a specific file or module path.

        Args:
            path: File or module path

        Returns:
            List of chunks for that path
        """
        # This is a simple implementation; a real one might use filters
        results = self.vector_store.search(
            query=path,
            top_k=100,  # Get many results
        )

        # Filter to exact path matches
        matching_chunks = []
        for chunk, score in results:
            if chunk.path == path or path in chunk.path:
                matching_chunks.append(chunk)

        return matching_chunks
