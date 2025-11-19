"""Message models for LLM interactions."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Message roles in a conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LlmMessage(BaseModel):
    """Represents a message in an LLM conversation."""
    role: MessageRole
    content: str

    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary format for API calls."""
        return {
            "role": self.role.value,
            "content": self.content,
        }


class TokenUsage(BaseModel):
    """Token usage statistics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LlmResponse(BaseModel):
    """Encapsulates a response from an LLM."""
    content: str = Field(description="The response text")
    model: str = Field(description="Model that generated this response")
    finish_reason: Optional[str] = None
    token_usage: Optional[TokenUsage] = None
    latency_ms: float = Field(default=0.0, description="Response latency in milliseconds")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def get_message(self) -> LlmMessage:
        """Get the response as an LlmMessage."""
        return LlmMessage(role=MessageRole.ASSISTANT, content=self.content)


class LlmParameters(BaseModel):
    """Parameters for LLM API calls."""
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    stop_sequences: List[str] = Field(default_factory=list)

    def to_anthropic_params(self) -> Dict[str, Any]:
        """Convert to Anthropic API parameters."""
        params: Dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }
        if self.stop_sequences:
            params["stop_sequences"] = self.stop_sequences
        return params

    def to_openai_params(self) -> Dict[str, Any]:
        """Convert to OpenAI API parameters."""
        params: Dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }
        if self.stop_sequences:
            params["stop"] = self.stop_sequences
        return params
