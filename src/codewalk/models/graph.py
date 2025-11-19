"""Graph database models for code relationships."""

from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class RelationType(str, Enum):
    """Types of relationships between code entities."""
    IMPORTS = "IMPORTS"
    EXPORTS = "EXPORTS"
    BELONGS_TO = "BELONGS_TO"
    CALLS = "CALLS"
    INHERITS = "INHERITS"
    IMPLEMENTS = "IMPLEMENTS"
    DEFINED_IN = "DEFINED_IN"
    DEPENDS_ON = "DEPENDS_ON"
    USES = "USES"
    REFERENCES = "REFERENCES"
    CONTAINS = "CONTAINS"


class GraphNode(BaseModel):
    """Base class for graph nodes."""
    id: str
    label: str  # Node type (File, Class, Function, etc.)
    properties: Dict[str, Any] = Field(default_factory=dict)


class FileNode(GraphNode):
    """Represents a file in the dependency graph."""
    label: str = "File"
    path: str
    language: str
    loc: int


class ClassNode(GraphNode):
    """Represents a class in the dependency graph."""
    label: str = "Class"
    name: str
    file_path: str


class FunctionNode(GraphNode):
    """Represents a function in the dependency graph."""
    label: str = "Function"
    name: str
    signature: str
    file_path: str


class ModuleNode(GraphNode):
    """Represents a module in the dependency graph."""
    label: str = "Module"
    name: str
    path: str


class PackageNode(GraphNode):
    """Represents an external package."""
    label: str = "Package"
    name: str
    version: Optional[str] = None


class Relationship(BaseModel):
    """Represents a relationship between two nodes."""
    id: str
    type: RelationType
    source_id: str
    target_id: str
    properties: Dict[str, Any] = Field(default_factory=dict)


class DependencyGraph(BaseModel):
    """A graph of code dependencies."""
    nodes: Dict[str, GraphNode] = Field(default_factory=dict)
    relationships: Dict[str, Relationship] = Field(default_factory=dict)

    def add_node(self, node: GraphNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.id] = node

    def add_relationship(self, relationship: Relationship) -> None:
        """Add a relationship to the graph."""
        self.relationships[relationship.id] = relationship

    def get_dependencies(self, node_id: str, depth: int = 1) -> Dict[str, GraphNode]:
        """Get all dependencies of a node up to a certain depth."""
        if depth <= 0:
            return {}

        dependencies = {}
        for rel in self.relationships.values():
            if rel.source_id == node_id:
                target_node = self.nodes.get(rel.target_id)
                if target_node:
                    dependencies[rel.target_id] = target_node
                    # Recursively get dependencies
                    if depth > 1:
                        nested_deps = self.get_dependencies(rel.target_id, depth - 1)
                        dependencies.update(nested_deps)

        return dependencies

    def get_dependents(self, node_id: str, depth: int = 1) -> Dict[str, GraphNode]:
        """Get all nodes that depend on this node up to a certain depth."""
        if depth <= 0:
            return {}

        dependents = {}
        for rel in self.relationships.values():
            if rel.target_id == node_id:
                source_node = self.nodes.get(rel.source_id)
                if source_node:
                    dependents[rel.source_id] = source_node
                    # Recursively get dependents
                    if depth > 1:
                        nested_deps = self.get_dependents(rel.source_id, depth - 1)
                        dependents.update(nested_deps)

        return dependents
