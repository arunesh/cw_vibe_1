"""System-wide architecture extraction (Level 4)."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from codewalk.llm import LlmModel, LlmParameters, LlmTask
from codewalk.models import (
    FileStructure,
    ModuleArchitecture,
    SystemArchitecture,
)


class SystemExtractor:
    """Extracts system-wide architecture."""

    SYSTEM_PROMPT = """Analyze this codebase and provide a comprehensive system architecture summary.

Project: {project_name}
Total Files: {total_files}
Total Modules: {total_modules}

Modules:
{modules}

Tech Stack Detected:
{tech_stack}

External Dependencies:
{dependencies}

Please provide:
1. **Architectural Style**: What is the overall architectural style (monolith, microservices, modular monolith, etc.)?
2. **Major Components**: Identify 3-5 major components and their relationships
3. **Communication Patterns**: How do components communicate?
4. **Data Management**: What data stores and management patterns are used?
5. **Cross-Cutting Concerns**: How are logging, security, error handling implemented?

Be concise but comprehensive."""

    def __init__(self, llm_model: LlmModel):
        """
        Initialize the system extractor.

        Args:
            llm_model: LLM model to use
        """
        self.llm = llm_model
        self.parameters = LlmParameters(
            temperature=0.3,
            max_tokens=2000,
        )

    def extract_system_architecture(
        self,
        project_name: str,
        file_structures: Dict[str, FileStructure],
        modules: List[ModuleArchitecture],
    ) -> SystemArchitecture:
        """
        Extract system-wide architecture.

        Args:
            project_name: Name of the project
            file_structures: Map of file_path -> FileStructure
            modules: List of module architectures

        Returns:
            SystemArchitecture instance
        """
        # Detect tech stack
        tech_stack = self._detect_tech_stack(file_structures)

        # Extract dependencies
        dependencies = self._extract_external_dependencies(file_structures)

        # Generate system summary using LLM
        prompt = self._prepare_prompt(
            project_name,
            file_structures,
            modules,
            tech_stack,
            dependencies,
        )

        task = LlmTask(
            model=self.llm,
            system_prompt="You are an expert software architect analyzing system architecture.",
            parameters=self.parameters,
        )

        task.add_user_message(prompt)
        response = task.complete()

        # Parse response
        sections = self._parse_response(response.content)

        # Extract data stores
        data_stores = self._identify_data_stores(dependencies, file_structures)

        # Extract external services
        external_services = self._identify_external_services(dependencies)

        # Extract communication patterns
        comm_patterns = self._extract_communication_patterns(sections)

        # Extract cross-cutting concerns
        cross_cutting = self._extract_cross_cutting_concerns(sections, file_structures)

        return SystemArchitecture(
            project_name=project_name,
            architectural_style=sections.get("Architectural Style", ""),
            modules=modules,
            tech_stack=tech_stack,
            data_stores=data_stores,
            external_services=external_services,
            communication_patterns=comm_patterns,
            cross_cutting_concerns=cross_cutting,
            summary=sections.get("Major Components", ""),
        )

    def _detect_tech_stack(
        self,
        file_structures: Dict[str, FileStructure],
    ) -> Dict[str, List[str]]:
        """Detect technologies used in the codebase."""
        tech_stack: Dict[str, List[str]] = defaultdict(set)

        # Language detection
        languages = set()
        for file_struct in file_structures.values():
            languages.add(file_struct.metadata.language.value)

        tech_stack["Languages"] = list(languages)

        # Framework detection based on imports
        frameworks = set()
        databases = set()
        testing = set()
        web_frameworks = set()

        framework_patterns = {
            "django": "Django",
            "flask": "Flask",
            "fastapi": "FastAPI",
            "express": "Express.js",
            "react": "React",
            "vue": "Vue.js",
            "angular": "Angular",
            "nest": "NestJS",
            "spring": "Spring",
        }

        db_patterns = {
            "sqlalchemy": "SQLAlchemy",
            "mongoose": "MongoDB",
            "prisma": "Prisma",
            "typeorm": "TypeORM",
            "sequelize": "Sequelize",
            "psycopg": "PostgreSQL",
            "mysql": "MySQL",
            "redis": "Redis",
        }

        test_patterns = {
            "pytest": "pytest",
            "jest": "Jest",
            "mocha": "Mocha",
            "junit": "JUnit",
            "unittest": "unittest",
        }

        for file_struct in file_structures.values():
            for imp in file_struct.imports:
                source_lower = imp.source.lower()

                # Check frameworks
                for pattern, name in framework_patterns.items():
                    if pattern in source_lower:
                        web_frameworks.add(name)

                # Check databases
                for pattern, name in db_patterns.items():
                    if pattern in source_lower:
                        databases.add(name)

                # Check testing
                for pattern, name in test_patterns.items():
                    if pattern in source_lower:
                        testing.add(name)

        if web_frameworks:
            tech_stack["Web Frameworks"] = list(web_frameworks)
        if databases:
            tech_stack["Databases"] = list(databases)
        if testing:
            tech_stack["Testing"] = list(testing)

        # Convert sets to lists
        return {k: list(v) if isinstance(v, set) else v for k, v in tech_stack.items()}

    def _extract_external_dependencies(
        self,
        file_structures: Dict[str, FileStructure],
    ) -> List[str]:
        """Extract external dependencies."""
        dependencies = set()

        for file_struct in file_structures.values():
            for imp in file_struct.imports:
                if imp.is_external:
                    # Get base package name
                    base = imp.source.split("/")[0].split(".")[0]
                    if base and not base.startswith("."):
                        dependencies.add(base)

        return sorted(list(dependencies))[:30]  # Top 30

    def _identify_data_stores(
        self,
        dependencies: List[str],
        file_structures: Dict[str, FileStructure],
    ) -> List[str]:
        """Identify data stores used."""
        data_stores = []

        db_keywords = [
            "postgres", "postgresql", "mysql", "sqlite", "mongo", "mongodb",
            "redis", "dynamodb", "cassandra", "elasticsearch", "sqlalchemy",
            "typeorm", "prisma", "sequelize", "mongoose"
        ]

        for dep in dependencies:
            for keyword in db_keywords:
                if keyword in dep.lower():
                    data_stores.append(dep)
                    break

        return data_stores

    def _identify_external_services(self, dependencies: List[str]) -> List[str]:
        """Identify external services."""
        external_services = []

        service_keywords = [
            "aws", "azure", "gcp", "stripe", "twilio", "sendgrid",
            "mailgun", "auth0", "oauth", "firebase", "supabase"
        ]

        for dep in dependencies:
            for keyword in service_keywords:
                if keyword in dep.lower():
                    external_services.append(dep)
                    break

        return external_services

    def _extract_communication_patterns(self, sections: Dict[str, str]) -> List[str]:
        """Extract communication patterns from LLM response."""
        comm_text = sections.get("Communication Patterns", "")
        patterns = []

        # Extract bullet points or sentences
        for line in comm_text.split("\n"):
            line = line.strip()
            if line.startswith("-") or line.startswith("*"):
                patterns.append(line[1:].strip())
            elif line and not line.startswith("**"):
                patterns.append(line)

        return patterns[:10]  # Top 10

    def _extract_cross_cutting_concerns(
        self,
        sections: Dict[str, str],
        file_structures: Dict[str, FileStructure],
    ) -> Dict[str, str]:
        """Extract cross-cutting concerns."""
        concerns = {}

        cc_text = sections.get("Cross-Cutting Concerns", "")

        # Common concerns to look for
        concern_keywords = {
            "logging": ["logging", "logger", "log"],
            "security": ["security", "auth", "authentication", "authorization"],
            "error_handling": ["error", "exception", "try", "catch"],
            "monitoring": ["monitoring", "metrics", "tracing"],
            "caching": ["cache", "redis", "memcache"],
        }

        # Extract from LLM response
        for concern, keywords in concern_keywords.items():
            for line in cc_text.split("\n"):
                for keyword in keywords:
                    if keyword.lower() in line.lower():
                        concerns[concern] = line.strip("- *").strip()
                        break
                if concern in concerns:
                    break

        # Also detect from imports
        if "logging" not in concerns:
            for file_struct in file_structures.values():
                for imp in file_struct.imports:
                    if "logging" in imp.source.lower():
                        concerns["logging"] = "Uses standard logging library"
                        break

        return concerns

    def _prepare_prompt(
        self,
        project_name: str,
        file_structures: Dict[str, FileStructure],
        modules: List[ModuleArchitecture],
        tech_stack: Dict[str, List[str]],
        dependencies: List[str],
    ) -> str:
        """Prepare prompt for system analysis."""
        # Format modules
        modules_text = ""
        for module in modules[:15]:  # Limit to 15 modules
            modules_text += f"\n**{module.name}** ({module.path}):\n"
            modules_text += f"  Purpose: {module.summary[:150]}...\n"
            modules_text += f"  Pattern: {module.architecture_pattern}\n"
            modules_text += f"  Files: {len(module.files)}\n"

        if len(modules) > 15:
            modules_text += f"\n... and {len(modules) - 15} more modules"

        # Format tech stack
        tech_text = ""
        for category, items in tech_stack.items():
            tech_text += f"\n{category}: {', '.join(items)}"

        # Format dependencies
        deps_text = ", ".join(dependencies[:30])
        if len(dependencies) > 30:
            deps_text += f" ... and {len(dependencies) - 30} more"

        return self.SYSTEM_PROMPT.format(
            project_name=project_name,
            total_files=len(file_structures),
            total_modules=len(modules),
            modules=modules_text,
            tech_stack=tech_text,
            dependencies=deps_text or "None detected",
        )

    def _parse_response(self, response: str) -> Dict[str, str]:
        """Parse LLM response into sections."""
        sections = {}
        current_section = None
        current_content = []

        for line in response.split("\n"):
            line = line.strip()

            if line.startswith("**") and line.endswith("**"):
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()
                current_section = line.strip("*").strip(":").strip()
                current_content = []
            elif line.startswith("#"):
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()
                current_section = line.lstrip("#").strip(":").strip()
                current_content = []
            elif current_section:
                current_content.append(line)

        if current_section:
            sections[current_section] = "\n".join(current_content).strip()

        return sections
