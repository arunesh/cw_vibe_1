"""Semantic summary generation using LLMs (Level 2)."""

from datetime import datetime
from typing import List, Optional

from codewalk.llm import LlmModel, LlmParameters, LlmTask, MessageRole
from codewalk.models import FileStructure, SemanticSummary


class SemanticExtractor:
    """Generates semantic summaries of code using LLMs."""

    SUMMARY_PROMPT_TEMPLATE = """Analyze this code unit and provide a detailed summary following this structure:

1. **Primary Responsibility**: Describe the main purpose in 1-2 sentences
2. **Key Operations**: List the important functions/methods and their purposes
3. **Dependencies**: Identify important dependencies and explain why they're used
4. **Design Patterns**: Note any design patterns employed
5. **Implementation Details**: Highlight notable implementation choices
6. **Potential Issues**: Identify technical debt or security concerns if any

File: {file_path}
Language: {language}

Symbols:
{symbols}

Imports:
{imports}

Code:
```{language}
{code}
```

Provide a comprehensive but concise analysis."""

    def __init__(self, llm_model: LlmModel):
        """
        Initialize the semantic extractor.

        Args:
            llm_model: LLM model to use for generating summaries
        """
        self.llm = llm_model
        self.parameters = LlmParameters(
            temperature=0.3,  # Lower temperature for more consistent output
            max_tokens=1000,
        )

    def generate_summary(
        self,
        file_structure: FileStructure,
        code_content: str,
    ) -> SemanticSummary:
        """
        Generate a semantic summary for a file.

        Args:
            file_structure: Parsed file structure
            code_content: Original code content

        Returns:
            SemanticSummary with extracted information
        """
        # Prepare the prompt
        prompt = self._prepare_prompt(file_structure, code_content)

        # Create LLM task
        task = LlmTask(
            model=self.llm,
            system_prompt="You are an expert code analyst. Analyze code and provide clear, "
                         "concise summaries focusing on architecture, design patterns, and "
                         "implementation details.",
            parameters=self.parameters,
        )

        # Add the user message
        task.add_user_message(prompt)

        # Get the completion
        response = task.complete()

        # Parse the response into a SemanticSummary
        return self._parse_response(
            response.content,
            file_structure.metadata.path,
            file_structure,
        )

    def _prepare_prompt(
        self,
        file_structure: FileStructure,
        code_content: str,
    ) -> str:
        """Prepare the prompt for the LLM."""
        # Format symbols
        symbols_text = ""
        for symbol in file_structure.symbols:
            symbols_text += f"- {symbol.type.value}: {symbol.name}"
            if symbol.signature:
                symbols_text += f" ({symbol.signature[:100]}...)" if len(symbol.signature) > 100 else f" ({symbol.signature})"
            symbols_text += "\n"

        if not symbols_text:
            symbols_text = "No symbols extracted"

        # Format imports
        imports_text = ""
        for imp in file_structure.imports:
            if imp.symbols:
                imports_text += f"- from {imp.source} import {', '.join(imp.symbols[:5])}\n"
            else:
                imports_text += f"- import {imp.source}\n"

        if not imports_text:
            imports_text = "No imports"

        # Truncate code if too long (keep first 3000 chars for context)
        code = code_content
        if len(code) > 3000:
            code = code[:3000] + "\n... (truncated)"

        return self.SUMMARY_PROMPT_TEMPLATE.format(
            file_path=file_structure.metadata.path,
            language=file_structure.metadata.language.value,
            symbols=symbols_text,
            imports=imports_text,
            code=code,
        )

    def _parse_response(
        self,
        response: str,
        file_path: str,
        file_structure: FileStructure,
    ) -> SemanticSummary:
        """
        Parse the LLM response into a SemanticSummary.

        Args:
            response: LLM response text
            file_path: Path to the file
            file_structure: Original file structure

        Returns:
            SemanticSummary instance
        """
        # Extract sections from the response
        sections = self._extract_sections(response)

        # Extract responsibilities
        responsibilities = self._extract_list_items(
            sections.get("Key Operations", "")
        )

        # Extract patterns
        patterns = self._extract_list_items(
            sections.get("Design Patterns", "")
        )

        # Extract dependencies
        dependencies = {}
        deps_section = sections.get("Dependencies", "")
        for line in deps_section.split("\n"):
            line = line.strip()
            if ":" in line and line.startswith("-"):
                parts = line[1:].split(":", 1)
                if len(parts) == 2:
                    dep_name = parts[0].strip()
                    reason = parts[1].strip()
                    dependencies[dep_name] = reason

        # If no dependencies extracted, use imports from file structure
        if not dependencies:
            for imp in file_structure.imports:
                dependencies[imp.source] = "Used in implementation"

        # Extract technical debt
        technical_debt = self._extract_list_items(
            sections.get("Potential Issues", "")
        )

        # Create the summary
        primary_resp = sections.get("Primary Responsibility", "")
        full_summary = f"{primary_resp}\n\n{sections.get('Implementation Details', '')}"

        return SemanticSummary(
            file_path=file_path,
            summary=full_summary.strip(),
            responsibilities=responsibilities or ["Code implementation"],
            patterns=patterns,
            dependencies=dependencies,
            technical_debt=technical_debt,
            security_concerns=[],  # Could be enhanced to extract security concerns
            generated_at=datetime.now(),
        )

    def _extract_sections(self, text: str) -> dict[str, str]:
        """Extract sections from the response."""
        sections = {}
        current_section = None
        current_content = []

        for line in text.split("\n"):
            line = line.strip()

            # Check if this is a section header
            if line.startswith("**") and line.endswith("**"):
                # Save previous section
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()

                # Start new section
                current_section = line.strip("*").strip(":").strip()
                current_content = []
            elif line.startswith("#"):
                # Alternative section header format
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()

                current_section = line.lstrip("#").strip(":").strip()
                current_content = []
            elif current_section:
                current_content.append(line)

        # Save last section
        if current_section:
            sections[current_section] = "\n".join(current_content).strip()

        return sections

    def _extract_list_items(self, text: str) -> List[str]:
        """Extract list items from text."""
        items = []
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("-") or line.startswith("*"):
                item = line[1:].strip()
                if item:
                    items.append(item)
            elif line and not line.startswith("**"):
                # Non-bullet text, add as item
                items.append(line)

        return items

    def generate_batch_summaries(
        self,
        file_structures: List[tuple[FileStructure, str]],
    ) -> List[SemanticSummary]:
        """
        Generate summaries for multiple files.

        Args:
            file_structures: List of (FileStructure, code_content) tuples

        Returns:
            List of SemanticSummary instances
        """
        summaries = []
        for file_structure, code_content in file_structures:
            try:
                summary = self.generate_summary(file_structure, code_content)
                summaries.append(summary)
            except Exception as e:
                # Log error but continue with other files
                print(f"Error generating summary for {file_structure.metadata.path}: {e}")
                # Create a minimal summary
                summaries.append(
                    SemanticSummary(
                        file_path=file_structure.metadata.path,
                        summary=f"File containing {len(file_structure.symbols)} symbols",
                        responsibilities=["Code implementation"],
                        dependencies={imp.source: "Dependency" for imp in file_structure.imports},
                        generated_at=datetime.now(),
                    )
                )

        return summaries
