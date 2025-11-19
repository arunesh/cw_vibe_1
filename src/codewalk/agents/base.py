"""Base agent class."""

from abc import ABC, abstractmethod
from typing import List

from codewalk.llm import LlmModel, LlmParameters, LlmTask
from codewalk.models import CodeChunk, Query, Response
from codewalk.retrieval import ContextRetriever


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    def __init__(
        self,
        llm_model: LlmModel,
        retriever: ContextRetriever,
        parameters: LlmParameters | None = None,
    ):
        """
        Initialize the agent.

        Args:
            llm_model: LLM model to use
            retriever: Context retriever for finding relevant code
            parameters: Optional LLM parameters
        """
        self.llm = llm_model
        self.retriever = retriever
        self.parameters = parameters or LlmParameters(temperature=0.3, max_tokens=2000)

    @abstractmethod
    def get_system_prompt(self) -> str:
        """
        Get the system prompt for this agent.

        Returns:
            System prompt string
        """
        pass

    @abstractmethod
    def process_query(self, query: Query) -> Response:
        """
        Process a query and generate a response.

        Args:
            query: The user query

        Returns:
            Response with answer and evidence
        """
        pass

    def _format_context(self, chunks: List[CodeChunk]) -> str:
        """
        Format retrieved chunks into context for the LLM.

        Args:
            chunks: List of code chunks

        Returns:
            Formatted context string
        """
        if not chunks:
            return "No relevant context found."

        context = "# Relevant Context\n\n"

        for i, chunk in enumerate(chunks, 1):
            context += f"## Context {i}: {chunk.path}\n"
            context += f"**Type**: {chunk.type.value} | **Level**: {chunk.level.value}\n\n"
            context += f"**Summary**: {chunk.summary}\n\n"

            if chunk.symbols:
                context += f"**Symbols**: {', '.join(chunk.symbols[:10])}\n\n"

            # Add content (truncated if too long)
            content = chunk.content
            if len(content) > 1000:
                content = content[:1000] + "\n... (truncated)"

            context += f"```\n{content}\n```\n\n"
            context += "---\n\n"

        return context

    def _create_task(self, system_prompt: str) -> LlmTask:
        """
        Create an LLM task with the agent's configuration.

        Args:
            system_prompt: System prompt to use

        Returns:
            Configured LlmTask
        """
        return LlmTask(
            model=self.llm,
            system_prompt=system_prompt,
            parameters=self.parameters,
        )
