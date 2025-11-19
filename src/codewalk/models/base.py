"""Base models for code entities."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Language(str, Enum):
    """Supported programming languages."""
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    CPP = "cpp"
    GO = "go"
    RUST = "rust"
    RUBY = "ruby"
    PHP = "php"
    CSHARP = "csharp"
    UNKNOWN = "unknown"


class SymbolType(str, Enum):
    """Types of code symbols."""
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    INTERFACE = "interface"
    VARIABLE = "variable"
    CONSTANT = "constant"
    ENUM = "enum"
    TYPE_ALIAS = "type_alias"
    MODULE = "module"


class HierarchyLevel(int, Enum):
    """Levels in the hierarchical context extraction."""
    RAW_CODE = 0
    SYNTACTIC = 1
    SEMANTIC = 2
    MODULE = 3
    SYSTEM = 4
    CROSS_CUTTING = 5


class FileMetadata(BaseModel):
    """Metadata about a source code file (Level 0)."""
    path: str
    language: Language
    loc: int = Field(description="Lines of code")
    size_bytes: int
    last_modified: datetime
    complexity_score: Optional[float] = None
    hash: str = Field(description="Content hash for deduplication")


class Symbol(BaseModel):
    """Represents a code symbol (Level 1)."""
    name: str
    type: SymbolType
    file_path: str
    line_start: int
    line_end: int
    signature: Optional[str] = None
    docstring: Optional[str] = None
    parameters: List[Dict[str, Any]] = Field(default_factory=list)
    return_type: Optional[str] = None
    modifiers: List[str] = Field(default_factory=list, description="public, private, static, etc.")
    decorators: List[str] = Field(default_factory=list)


class ImportDeclaration(BaseModel):
    """Represents an import/require statement."""
    source: str = Field(description="Module being imported")
    symbols: List[str] = Field(default_factory=list, description="Specific symbols imported")
    alias: Optional[str] = None
    is_external: bool = Field(description="Whether this is an external dependency")


class FileStructure(BaseModel):
    """Syntactic structure of a file (Level 1)."""
    metadata: FileMetadata
    symbols: List[Symbol]
    imports: List[ImportDeclaration]
    exports: List[str] = Field(default_factory=list)
    ast_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Simplified AST representation"
    )


class SemanticSummary(BaseModel):
    """Natural language summary of a code unit (Level 2)."""
    file_path: str
    summary: str = Field(description="100-300 token natural language summary")
    responsibilities: List[str] = Field(description="Key responsibilities")
    patterns: List[str] = Field(default_factory=list, description="Design patterns used")
    dependencies: Dict[str, str] = Field(
        default_factory=dict,
        description="Dependency -> reason for use"
    )
    technical_debt: List[str] = Field(default_factory=list)
    security_concerns: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


class ModuleArchitecture(BaseModel):
    """Module/component architecture (Level 3)."""
    name: str
    path: str
    summary: str
    files: List[str]
    public_api: List[str] = Field(description="Public interfaces, endpoints, exports")
    architecture_pattern: str = Field(
        description="e.g., 3-layer, MVC, hexagonal",
        default=""
    )
    internal_structure: str = Field(description="Internal organization")
    dependencies: Dict[str, str] = Field(default_factory=dict)
    data_flow: str = Field(default="", description="How data flows through the module")
    state_management: str = Field(default="", description="How state is managed")


class SystemArchitecture(BaseModel):
    """System-wide architecture (Level 4)."""
    project_name: str
    architectural_style: str = Field(description="e.g., microservices, monolith, modular monolith")
    modules: List[ModuleArchitecture]
    tech_stack: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Category -> technologies"
    )
    data_stores: List[str] = Field(default_factory=list)
    external_services: List[str] = Field(default_factory=list)
    communication_patterns: List[str] = Field(default_factory=list)
    cross_cutting_concerns: Dict[str, str] = Field(
        default_factory=dict,
        description="Concern -> implementation approach"
    )
    summary: str = Field(default="")


class CrossCuttingKnowledge(BaseModel):
    """Cross-cutting knowledge (Level 5)."""
    patterns: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Pattern name -> locations where used"
    )
    conventions: List[str] = Field(default_factory=list)
    adrs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Architectural Decision Records"
    )
    anti_patterns: List[str] = Field(default_factory=list)
    performance_hotspots: List[str] = Field(default_factory=list)
    security_patterns: List[str] = Field(default_factory=list)


class ChunkType(str, Enum):
    """Types of code chunks."""
    FILE = "file"
    SYMBOL = "symbol"
    MODULE = "module"
    SYSTEM = "system"


class CodeChunk(BaseModel):
    """A chunk of code with metadata for retrieval."""
    id: str
    type: ChunkType
    level: HierarchyLevel
    content: str = Field(description="The actual code or summary content")
    summary: str = Field(description="Natural language summary of this chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    related_chunk_ids: List[str] = Field(
        default_factory=list,
        description="IDs of related chunks in the hierarchy"
    )
    tags: List[str] = Field(default_factory=list)
    path: str = Field(description="File path or module path")
    symbols: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=datetime.now)
