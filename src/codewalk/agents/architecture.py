"""Architecture Expert Agent."""

import time
from datetime import datetime

from codewalk.models import Evidence, Query, QueryType, Response

from .base import BaseAgent


class ArchitectureExpertAgent(BaseAgent):
    """Agent specialized in architectural analysis and guidance."""

    def get_system_prompt(self) -> str:
        """Get the system prompt for the architecture expert."""
        return """You are an expert software architect with deep knowledge of software design patterns,
architectural styles, and best practices. Your role is to:

1. Analyze code architecture at a high level
2. Identify architectural patterns (MVC, microservices, layered architecture, etc.)
3. Assess architectural quality and identify anti-patterns
4. Suggest architectural improvements
5. Explain design decisions and trade-offs
6. Evaluate technology choices

When answering questions:
- Focus on high-level structure and organization
- Identify patterns and architectural styles
- Consider scalability, maintainability, and modularity
- Provide concrete examples from the codebase
- Suggest improvements with clear reasoning

Always base your analysis on the provided code context."""

    def process_query(self, query: Query) -> Response:
        """Process an architectural query."""
        start_time = time.time()

        # Retrieve relevant context (focus on architectural chunks)
        chunks = self.retriever.retrieve(
            query=query.text,
            query_type=QueryType.ARCHITECTURAL,
            top_k=10,
        )

        # Format context
        context = self._format_context(chunks)

        # Create the prompt
        prompt = f"""Question: {query.text}

Please analyze the architecture based on the following context:

{context}

Provide a comprehensive answer that:
1. Directly addresses the question
2. References specific parts of the codebase as evidence
3. Explains architectural patterns and design decisions
4. Suggests improvements if relevant

Answer:"""

        # Create task and get response
        task = self._create_task(self.get_system_prompt())
        task.add_user_message(prompt)
        llm_response = task.complete()

        # Extract evidence from chunks
        evidence = []
        for i, chunk in enumerate(chunks[:5], 1):  # Top 5 as evidence
            evidence.append(
                Evidence(
                    source=chunk.path,
                    content=chunk.summary,
                    relevance_score=1.0 - (i * 0.1),  # Decreasing relevance
                    explanation=f"Relevant {chunk.type.value} for architectural analysis",
                )
            )

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000

        return Response(
            query_id=query.id,
            answer=llm_response.content,
            evidence=evidence,
            confidence=0.85,
            agent_used="ArchitectureExpertAgent",
            processing_time_ms=processing_time,
            timestamp=datetime.now(),
        )
