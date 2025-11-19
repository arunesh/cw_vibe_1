"""ChromaDB vector store implementation."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from codewalk.models import CodeChunk, HierarchyLevel, ChunkType

from .base import VectorStore


class ChromaVectorStore(VectorStore):
    """Vector store implementation using ChromaDB."""

    def __init__(
        self,
        persist_directory: str = "./data/vector_db",
        collection_name: str = "codewalk",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
    ):
        """
        Initialize ChromaDB vector store.

        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
            embedding_model: Name of the sentence transformer model
        """
        if not CHROMA_AVAILABLE:
            raise ImportError(
                "chromadb and sentence-transformers are required. "
                "Install with: pip install chromadb sentence-transformers"
            )

        # Create persist directory
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.Client(
            Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False,
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Codewalk code chunks"},
        )

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)

    def add_chunks(self, chunks: List[CodeChunk]) -> None:
        """Add chunks to the vector store."""
        if not chunks:
            return

        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        metadatas = []
        documents = []

        for chunk in chunks:
            # Generate embedding
            text_to_embed = f"{chunk.summary}\n\n{chunk.content[:1000]}"
            embedding = self.embedding_model.encode(text_to_embed).tolist()

            # Prepare metadata (ChromaDB requires simple types)
            metadata = {
                "type": chunk.type.value,
                "level": chunk.level.value,
                "path": chunk.path,
                "tags": ",".join(chunk.tags),
                "num_symbols": len(chunk.symbols),
                "num_dependencies": len(chunk.dependencies),
            }

            # Add chunk metadata
            for key, value in chunk.metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value

            ids.append(chunk.id)
            embeddings.append(embedding)
            metadatas.append(metadata)
            documents.append(chunk.summary)

        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )

        # Store full chunks separately (as ChromaDB has metadata limitations)
        self._store_full_chunks(chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[tuple[CodeChunk, float]]:
        """Search for similar chunks."""
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()

        # Prepare where filter
        where_filter = None
        if filters:
            where_conditions = []
            for key, value in filters.items():
                if isinstance(value, list):
                    # Multiple values - use $in operator
                    where_conditions.append({key: {"$in": [str(v) for v in value]}})
                else:
                    where_conditions.append({key: str(value)})

            if where_conditions:
                where_filter = {"$and": where_conditions} if len(where_conditions) > 1 else where_conditions[0]

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
        )

        # Load full chunks and compute scores
        output = []
        if results["ids"] and len(results["ids"]) > 0:
            for i, chunk_id in enumerate(results["ids"][0]):
                chunk = self._load_full_chunk(chunk_id)
                if chunk:
                    # Distance to similarity (ChromaDB returns distance, lower is better)
                    distance = results["distances"][0][i] if results["distances"] else 0
                    similarity = 1.0 / (1.0 + distance)  # Convert distance to similarity
                    output.append((chunk, similarity))

        return output

    def get_chunk(self, chunk_id: str) -> Optional[CodeChunk]:
        """Get a specific chunk by ID."""
        return self._load_full_chunk(chunk_id)

    def delete_all(self) -> None:
        """Delete all chunks from the store."""
        # Delete collection
        self.client.delete_collection(self.collection.name)

        # Recreate empty collection
        self.collection = self.client.create_collection(
            name=self.collection.name,
            metadata={"description": "Codewalk code chunks"},
        )

        # Delete full chunks storage
        chunks_dir = Path(self.client._settings.persist_directory) / "full_chunks"
        if chunks_dir.exists():
            import shutil
            shutil.rmtree(chunks_dir)

    def _store_full_chunks(self, chunks: List[CodeChunk]) -> None:
        """Store full chunk data separately."""
        chunks_dir = Path(self.client._settings.persist_directory) / "full_chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        for chunk in chunks:
            chunk_file = chunks_dir / f"{chunk.id}.json"
            with open(chunk_file, "w") as f:
                json.dump(chunk.model_dump(), f, indent=2, default=str)

    def _load_full_chunk(self, chunk_id: str) -> Optional[CodeChunk]:
        """Load full chunk data."""
        chunks_dir = Path(self.client._settings.persist_directory) / "full_chunks"
        chunk_file = chunks_dir / f"{chunk_id}.json"

        if not chunk_file.exists():
            return None

        with open(chunk_file, "r") as f:
            data = json.load(f)

        return CodeChunk(**data)
