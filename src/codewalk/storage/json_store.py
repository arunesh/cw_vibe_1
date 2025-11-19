"""JSON file-based document store."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import DocumentStore


class JsonDocumentStore(DocumentStore):
    """Simple JSON file-based document store."""

    def __init__(self, storage_dir: str = "./data/document_db"):
        """
        Initialize JSON document store.

        Args:
            storage_dir: Directory to store JSON files
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save(self, key: str, data: Dict[str, Any]) -> None:
        """Save a document."""
        # Sanitize key for filename
        safe_key = key.replace("/", "_").replace("\\", "_")
        file_path = self.storage_dir / f"{safe_key}.json"

        with open(file_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """Load a document."""
        safe_key = key.replace("/", "_").replace("\\", "_")
        file_path = self.storage_dir / f"{safe_key}.json"

        if not file_path.exists():
            return None

        with open(file_path, "r") as f:
            return json.load(f)

    def delete(self, key: str) -> None:
        """Delete a document."""
        safe_key = key.replace("/", "_").replace("\\", "_")
        file_path = self.storage_dir / f"{safe_key}.json"

        if file_path.exists():
            file_path.unlink()

    def list_keys(self) -> List[str]:
        """List all document keys."""
        keys = []
        for file_path in self.storage_dir.glob("*.json"):
            # Convert filename back to key
            key = file_path.stem
            keys.append(key)
        return keys
