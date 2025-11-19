"""Models for queries and responses."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryType(str, Enum):
    """Types of queries the system can handle."""
    ARCHITECTURAL = "architectural"  # High-level architecture questions
    CODE_ANALYSIS = "code_analysis"  # Detailed code analysis
    DEPENDENCY = "dependency"  # Dependency and data flow
    IMPLEMENTATION = "implementation"  # Implementation planning
    PATTERN = "pattern"  # Design patterns
    IMPACT = "impact"  # Impact analysis


class Query(BaseModel):
    """A user query to the system."""
    id: str
    text: str
    type: Optional[QueryType] = None
    context: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context from conversation"
    )
    timestamp: datetime = Field(default_factory=datetime.now)


class Evidence(BaseModel):
    """Supporting evidence for a response."""
    source: str = Field(description="File path or module name")
    content: str = Field(description="Code snippet or summary")
    line_range: Optional[tuple[int, int]] = None
    relevance_score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(description="Why this is relevant")


class Response(BaseModel):
    """Response to a user query."""
    query_id: str
    answer: str
    evidence: List[Evidence] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    agent_used: str = Field(description="Which agent generated this response")
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ImplementationPlan(BaseModel):
    """Detailed implementation plan for a feature."""
    feature_name: str
    summary: str
    subtasks: List[Dict[str, Any]] = Field(
        description="List of subtasks with descriptions, affected files, complexity"
    )
    affected_modules: List[str]
    estimated_complexity: str = Field(description="Low, Medium, High, Very High")
    risks: List[str] = Field(default_factory=list)
    testing_strategy: str
    implementation_order: List[str] = Field(description="Order to implement subtasks")
    dependencies: List[str] = Field(
        default_factory=list,
        description="What needs to be done first"
    )
