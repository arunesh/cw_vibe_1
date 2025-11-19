"""LLM model implementation supporting multiple providers."""

import os
import time
from enum import Enum
from typing import List, Optional

from anthropic import Anthropic
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .messages import LlmMessage, LlmParameters, LlmResponse, MessageRole, TokenUsage
from .trace import TraceProvider, ConsoleTraceProvider


class LlmProvider(str, Enum):
    """Supported LLM providers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class LlmModelType(str, Enum):
    """Available LLM models."""
    # Anthropic models
    CLAUDE_OPUS_4 = "claude-opus-4"
    CLAUDE_SONNET_4 = "claude-sonnet-4"
    CLAUDE_HAIKU_4 = "claude-haiku-4"

    # OpenAI models
    GPT_4 = "gpt-4"
    GPT_4_TURBO = "gpt-4-turbo-preview"
    GPT_35_TURBO = "gpt-3.5-turbo"


# Model to provider mapping
MODEL_PROVIDERS = {
    LlmModelType.CLAUDE_OPUS_4: LlmProvider.ANTHROPIC,
    LlmModelType.CLAUDE_SONNET_4: LlmProvider.ANTHROPIC,
    LlmModelType.CLAUDE_HAIKU_4: LlmProvider.ANTHROPIC,
    LlmModelType.GPT_4: LlmProvider.OPENAI,
    LlmModelType.GPT_4_TURBO: LlmProvider.OPENAI,
    LlmModelType.GPT_35_TURBO: LlmProvider.OPENAI,
}


class LlmModel:
    """Main class for interacting with LLM providers."""

    def __init__(
        self,
        model: LlmModelType,
        trace_provider: Optional[TraceProvider] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize LLM model.

        Args:
            model: The model to use
            trace_provider: Optional trace provider for logging
            api_key: Optional API key (will use env vars if not provided)
        """
        self.model = model
        self.provider = MODEL_PROVIDERS[model]
        self.trace_provider = trace_provider or ConsoleTraceProvider()

        # Initialize the appropriate client
        if self.provider == LlmProvider.ANTHROPIC:
            api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment")
            self.client = Anthropic(api_key=api_key)
        elif self.provider == LlmProvider.OPENAI:
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")
            self.client = OpenAI(api_key=api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def complete(
        self,
        messages: List[LlmMessage],
        parameters: Optional[LlmParameters] = None,
        system: Optional[str] = None,
    ) -> LlmResponse:
        """
        Get a completion from the LLM.

        Args:
            messages: List of messages in the conversation
            parameters: Optional parameters for the API call
            system: Optional system message

        Returns:
            LlmResponse with the completion
        """
        if parameters is None:
            parameters = LlmParameters()

        # Convert messages to API format
        message_dicts = [msg.to_dict() for msg in messages]

        # Log the request
        trace_id = self.trace_provider.log_request(
            model=self.model.value,
            messages=message_dicts,
            parameters=parameters.model_dump(),
        )

        start_time = time.time()

        try:
            if self.provider == LlmProvider.ANTHROPIC:
                response = self._complete_anthropic(message_dicts, parameters, system)
            elif self.provider == LlmProvider.OPENAI:
                response = self._complete_openai(message_dicts, parameters, system)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")

            latency_ms = (time.time() - start_time) * 1000
            response.latency_ms = latency_ms

            # Log the response
            self.trace_provider.log_response(
                trace_id=trace_id,
                response=response.content,
                metadata={
                    "tokens": response.token_usage.model_dump() if response.token_usage else {},
                    "latency_ms": latency_ms,
                    "finish_reason": response.finish_reason,
                },
            )

            return response

        except Exception as e:
            self.trace_provider.log_error(trace_id, e)
            raise

    def _complete_anthropic(
        self,
        messages: List[dict],
        parameters: LlmParameters,
        system: Optional[str],
    ) -> LlmResponse:
        """Complete using Anthropic API."""
        # Anthropic requires separating system messages
        api_params = parameters.to_anthropic_params()

        # Handle system message
        if system:
            api_params["system"] = system
        else:
            # Extract system message from messages if present
            if messages and messages[0]["role"] == "system":
                api_params["system"] = messages[0]["content"]
                messages = messages[1:]

        response = self.client.messages.create(
            model=self.model.value,
            messages=messages,
            **api_params,
        )

        # Extract content
        content = ""
        if response.content:
            content = response.content[0].text if hasattr(response.content[0], "text") else str(response.content[0])

        # Extract token usage
        token_usage = None
        if hasattr(response, "usage"):
            token_usage = TokenUsage(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            )

        return LlmResponse(
            content=content,
            model=self.model.value,
            finish_reason=response.stop_reason if hasattr(response, "stop_reason") else None,
            token_usage=token_usage,
        )

    def _complete_openai(
        self,
        messages: List[dict],
        parameters: LlmParameters,
        system: Optional[str],
    ) -> LlmResponse:
        """Complete using OpenAI API."""
        api_params = parameters.to_openai_params()

        # Add system message if provided
        if system:
            messages = [{"role": "system", "content": system}] + messages

        response = self.client.chat.completions.create(
            model=self.model.value,
            messages=messages,
            **api_params,
        )

        # Extract content
        content = response.choices[0].message.content or ""

        # Extract token usage
        token_usage = None
        if response.usage:
            token_usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )

        return LlmResponse(
            content=content,
            model=self.model.value,
            finish_reason=response.choices[0].finish_reason,
            token_usage=token_usage,
        )


class LlmTask:
    """
    Represents an LLM task with conversation history.

    This class manages a conversation with an LLM, maintaining message history
    and providing convenience methods for adding messages and getting completions.
    """

    def __init__(
        self,
        model: LlmModel,
        system_prompt: Optional[str] = None,
        parameters: Optional[LlmParameters] = None,
    ):
        """
        Initialize an LLM task.

        Args:
            model: The LLM model to use
            system_prompt: Optional system prompt
            parameters: Optional parameters for completions
        """
        self.model = model
        self.system_prompt = system_prompt
        self.parameters = parameters or LlmParameters()
        self.messages: List[LlmMessage] = []

    def add_message(self, role: MessageRole, content: str) -> None:
        """Add a message to the conversation history."""
        self.messages.append(LlmMessage(role=role, content=content))

    def add_user_message(self, content: str) -> None:
        """Add a user message to the conversation."""
        self.add_message(MessageRole.USER, content)

    def add_assistant_message(self, content: str) -> None:
        """Add an assistant message to the conversation."""
        self.add_message(MessageRole.ASSISTANT, content)

    def complete(self) -> LlmResponse:
        """Get a completion from the LLM based on current conversation history."""
        if not self.messages:
            raise ValueError("No messages in conversation")

        response = self.model.complete(
            messages=self.messages,
            parameters=self.parameters,
            system=self.system_prompt,
        )

        # Add the response to conversation history
        self.add_assistant_message(response.content)

        return response

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.messages.clear()

    def get_history(self) -> List[LlmMessage]:
        """Get the conversation history."""
        return self.messages.copy()
