"""Orchestrator Agent for coordinating specialized agents."""

import time
import uuid
from datetime import datetime
from typing import Dict, Optional

from codewalk.llm import LlmModel, LlmParameters
from codewalk.models import Query, QueryType, Response
from codewalk.retrieval import ContextRetriever

from .architecture import ArchitectureExpertAgent
from .base import BaseAgent


class OrchestratorAgent:
    """Meta-agent that coordinates other specialized agents."""

    def __init__(
        self,
        llm_model: LlmModel,
        retriever: ContextRetriever,
    ):
        """
        Initialize the orchestrator.

        Args:
            llm_model: LLM model to use
            retriever: Context retriever
        """
        self.llm = llm_model
        self.retriever = retriever

        # Initialize specialized agents
        self.agents: Dict[QueryType, BaseAgent] = {
            QueryType.ARCHITECTURAL: ArchitectureExpertAgent(llm_model, retriever),
            # Add more agents here as they're implemented
        }

        # Default agent for general queries
        self.default_agent = ArchitectureExpertAgent(llm_model, retriever)

    def process_query(self, query_text: str) -> Response:
        """
        Process a user query.

        Args:
            query_text: The user's question

        Returns:
            Response from the appropriate agent
        """
        # Create query object
        query = Query(
            id=str(uuid.uuid4()),
            text=query_text,
            type=self._classify_query(query_text),
        )

        # Select appropriate agent
        agent = self.agents.get(query.type, self.default_agent)

        # Process with selected agent
        return agent.process_query(query)

    def _classify_query(self, query_text: str) -> QueryType:
        """
        Classify the query type.

        Args:
            query_text: The query text

        Returns:
            QueryType classification
        """
        query_lower = query_text.lower()

        # Simple keyword-based classification
        architectural_keywords = [
            "architecture",
            "structure",
            "design",
            "pattern",
            "organize",
            "component",
            "module",
            "system",
        ]

        dependency_keywords = [
            "depend",
            "import",
            "use",
            "call",
            "flow",
            "data flow",
        ]

        implementation_keywords = [
            "implement",
            "how to",
            "add feature",
            "plan",
            "build",
        ]

        # Check for architectural queries
        if any(keyword in query_lower for keyword in architectural_keywords):
            return QueryType.ARCHITECTURAL

        # Check for dependency queries
        if any(keyword in query_lower for keyword in dependency_keywords):
            return QueryType.DEPENDENCY

        # Check for implementation queries
        if any(keyword in query_lower for keyword in implementation_keywords):
            return QueryType.IMPLEMENTATION

        # Default to architectural for now
        return QueryType.ARCHITECTURAL

    def chat(self, query_text: str) -> str:
        """
        Simple chat interface.

        Args:
            query_text: User's question

        Returns:
            Answer string
        """
        response = self.process_query(query_text)
        return response.answer
