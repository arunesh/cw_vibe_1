# Codewalk 

Goal: Build a code understanding system that uses a agentic LLM design to answer code reasoning and architectural queries about a large codebase.



## Implementation Milestones (Plan)

- Basic LLM calling and CLI.
    - Copy the cw/llm directory. Fix LlmResponse and LlmCompletion classes. 
    - LlmModel should take in a TraceProvider class and any other dependencies
    - LlmReponse should encapsulate a message.
    - LlmCompletion should be renamed LlmTask

- Implement Syntax mining with AST into a knowledge graph. 
