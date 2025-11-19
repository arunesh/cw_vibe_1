"""Base storage interfaces."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from codewalk.models import CodeChunk, DependencyGraph


class VectorStore(ABC):
    """Abstract base class for vector storage."""

    @abstractmethod
    def add_chunks(self, chunks: List[CodeChunk]) -> None:
        """
        Add chunks to the vector store.

        Args:
            chunks: List of code chunks to add
        """
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[tuple[CodeChunk, float]]:
        """
        Search for similar chunks.

        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional filters (e.g., {"level": [2, 3]})

        Returns:
            List of (chunk, similarity_score) tuples
        """
        pass

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[CodeChunk]:
        """
        Get a specific chunk by ID.

        Args:
            chunk_id: Chunk ID

        Returns:
            CodeChunk or None if not found
        """
        pass

    @abstractmethod
    def delete_all(self) -> None:
        """Delete all chunks from the store."""
        pass


class GraphStore(ABC):
    """Abstract base class for graph storage."""

    @abstractmethod
    def add_graph(self, graph: DependencyGraph) -> None:
        """
        Add a dependency graph to the store.

        Args:
            graph: Dependency graph to add
        """
        pass

    @abstractmethod
    def find_dependencies(
        self,
        node_id: str,
        depth: int = 1,
    ) -> List[str]:
        """
        Find dependencies of a node.

        Args:
            node_id: Node ID
            depth: How many levels to traverse

        Returns:
            List of node IDs that are dependencies
        """
        pass

    @abstractmethod
    def find_dependents(
        self,
        node_id: str,
        depth: int = 1,
    ) -> List[str]:
        """
        Find dependents of a node.

        Args:
            node_id: Node ID
            depth: How many levels to traverse

        Returns:
            List of node IDs that depend on this node
        """
        pass


class DocumentStore(ABC):
    """Abstract base class for document storage."""

    @abstractmethod
    def save(self, key: str, data: Dict[str, Any]) -> None:
        """
        Save a document.

        Args:
            key: Document key
            data: Document data
        """
        pass

    @abstractmethod
    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Load a document.

        Args:
            key: Document key

        Returns:
            Document data or None if not found
        """
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        """
        Delete a document.

        Args:
            key: Document key
        """
        pass

    @abstractmethod
    def list_keys(self) -> List[str]:
        """
        List all document keys.

        Returns:
            List of keys
        """
        pass
