"""Module and component architecture analysis (Level 3)."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from codewalk.llm import LlmModel, LlmParameters, LlmTask
from codewalk.models import (
    FileStructure,
    ModuleArchitecture,
    SemanticSummary,
)


class ModuleExtractor:
    """Extracts module-level architecture from codebase."""

    MODULE_SUMMARY_PROMPT = """Analyze this module and provide a comprehensive architectural summary.

Module: {module_name}
Path: {module_path}

Files in this module:
{files}

File Summaries:
{summaries}

Public API (exports):
{public_api}

Dependencies:
{dependencies}

Please provide:
1. **Module Purpose**: What is the primary purpose of this module?
2. **Architecture Pattern**: What architectural pattern does it follow (e.g., layered, MVC, repository pattern)?
3. **Public API**: Summarize the public interface
4. **Internal Structure**: How is the module organized internally?
5. **Data Flow**: How does data flow through this module?
6. **State Management**: How is state managed (if applicable)?

Be concise but comprehensive."""

    def __init__(self, llm_model: LlmModel):
        """
        Initialize the module extractor.

        Args:
            llm_model: LLM model to use
        """
        self.llm = llm_model
        self.parameters = LlmParameters(
            temperature=0.3,
            max_tokens=1500,
        )

    def extract_modules(
        self,
        file_structures: Dict[str, FileStructure],
        semantic_summaries: Dict[str, SemanticSummary],
    ) -> List[ModuleArchitecture]:
        """
        Extract module architectures from files.

        Args:
            file_structures: Map of file_path -> FileStructure
            semantic_summaries: Map of file_path -> SemanticSummary

        Returns:
            List of ModuleArchitecture instances
        """
        # Group files into modules based on directory structure
        modules = self._group_files_by_module(file_structures)

        # Generate architecture for each module
        module_architectures = []
        for module_path, file_paths in modules.items():
            try:
                architecture = self._analyze_module(
                    module_path,
                    file_paths,
                    file_structures,
                    semantic_summaries,
                )
                module_architectures.append(architecture)
            except Exception as e:
                print(f"Error analyzing module {module_path}: {e}")

        return module_architectures

    def _group_files_by_module(
        self,
        file_structures: Dict[str, FileStructure],
    ) -> Dict[str, List[str]]:
        """
        Group files into modules based on directory structure.

        Args:
            file_structures: Map of file_path -> FileStructure

        Returns:
            Map of module_path -> list of file paths
        """
        modules: Dict[str, List[str]] = defaultdict(list)

        for file_path in file_structures.keys():
            path_obj = Path(file_path)

            # Determine module path (parent directory)
            # For nested structures, we'll create hierarchical modules
            parts = path_obj.parts

            # Find the source root (common patterns: src/, lib/, app/)
            source_root_idx = 0
            for i, part in enumerate(parts):
                if part in ["src", "lib", "app", "pkg", "internal"]:
                    source_root_idx = i
                    break

            # Create module path from source root
            if source_root_idx < len(parts) - 1:
                # Get the first level directory after source root as module
                module_parts = parts[source_root_idx:source_root_idx + 2]
                module_path = str(Path(*module_parts))
            else:
                # Use parent directory
                module_path = str(path_obj.parent) if path_obj.parent != Path(".") else "root"

            modules[module_path].append(file_path)

        # Merge small modules (< 2 files) with their parent
        merged_modules: Dict[str, List[str]] = {}
        for module_path, files in modules.items():
            if len(files) >= 2 or "/" not in module_path:
                merged_modules[module_path] = files
            else:
                # Merge with parent
                parent = str(Path(module_path).parent)
                if parent not in merged_modules:
                    merged_modules[parent] = []
                merged_modules[parent].extend(files)

        return merged_modules

    def _analyze_module(
        self,
        module_path: str,
        file_paths: List[str],
        file_structures: Dict[str, FileStructure],
        semantic_summaries: Dict[str, SemanticSummary],
    ) -> ModuleArchitecture:
        """Analyze a single module."""
        # Collect public API
        public_api = self._extract_public_api(file_paths, file_structures)

        # Collect dependencies
        dependencies = self._extract_dependencies(file_paths, file_structures)

        # Generate summary using LLM
        prompt = self._prepare_module_prompt(
            module_path,
            file_paths,
            semantic_summaries,
            public_api,
            dependencies,
        )

        task = LlmTask(
            model=self.llm,
            system_prompt="You are an expert software architect analyzing module structure.",
            parameters=self.parameters,
        )

        task.add_user_message(prompt)
        response = task.complete()

        # Parse response
        sections = self._parse_response(response.content)

        # Extract module name from path
        module_name = Path(module_path).name or "root"

        return ModuleArchitecture(
            name=module_name,
            path=module_path,
            summary=sections.get("Module Purpose", ""),
            files=file_paths,
            public_api=public_api,
            architecture_pattern=sections.get("Architecture Pattern", ""),
            internal_structure=sections.get("Internal Structure", ""),
            dependencies=dependencies,
            data_flow=sections.get("Data Flow", ""),
            state_management=sections.get("State Management", ""),
        )

    def _extract_public_api(
        self,
        file_paths: List[str],
        file_structures: Dict[str, FileStructure],
    ) -> List[str]:
        """Extract public API from module files."""
        public_api = []

        for file_path in file_paths:
            if file_path not in file_structures:
                continue

            file_struct = file_structures[file_path]

            # Add exports
            for export in file_struct.exports:
                public_api.append(f"{Path(file_path).stem}.{export}")

            # Add public classes and functions
            for symbol in file_struct.symbols:
                if not symbol.name.startswith("_"):  # Not private
                    api_str = f"{symbol.type.value}: {symbol.name}"
                    if symbol.signature:
                        sig = symbol.signature[:100]
                        api_str += f" - {sig}"
                    public_api.append(api_str)

        return public_api[:20]  # Limit to top 20 for brevity

    def _extract_dependencies(
        self,
        file_paths: List[str],
        file_structures: Dict[str, FileStructure],
    ) -> Dict[str, str]:
        """Extract module dependencies."""
        dependencies: Dict[str, str] = {}
        dep_counts: Dict[str, int] = defaultdict(int)

        for file_path in file_paths:
            if file_path not in file_structures:
                continue

            file_struct = file_structures[file_path]

            for imp in file_struct.imports:
                if imp.is_external:
                    # External dependency
                    base_module = imp.source.split("/")[0].split(".")[0]
                    dep_counts[base_module] += 1
                else:
                    # Internal dependency
                    dep_counts[imp.source] += 1

        # Get top dependencies
        top_deps = sorted(dep_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        for dep, count in top_deps:
            dependencies[dep] = f"Used in {count} file(s)"

        return dependencies

    def _prepare_module_prompt(
        self,
        module_path: str,
        file_paths: List[str],
        semantic_summaries: Dict[str, SemanticSummary],
        public_api: List[str],
        dependencies: Dict[str, str],
    ) -> str:
        """Prepare prompt for module analysis."""
        module_name = Path(module_path).name or "root"

        # Format files
        files_text = "\n".join(f"- {Path(f).name}" for f in file_paths[:20])
        if len(file_paths) > 20:
            files_text += f"\n... and {len(file_paths) - 20} more files"

        # Format summaries
        summaries_text = ""
        for file_path in file_paths[:10]:  # Limit to 10 for context
            if file_path in semantic_summaries:
                summary = semantic_summaries[file_path]
                summaries_text += f"\n{Path(file_path).name}:\n"
                summaries_text += f"  {summary.summary[:200]}...\n"

        if len(file_paths) > 10:
            summaries_text += f"\n... and {len(file_paths) - 10} more files"

        # Format public API
        api_text = "\n".join(f"- {api}" for api in public_api[:15])
        if len(public_api) > 15:
            api_text += f"\n... and {len(public_api) - 15} more"

        # Format dependencies
        deps_text = "\n".join(f"- {dep}: {reason}" for dep, reason in dependencies.items())

        return self.MODULE_SUMMARY_PROMPT.format(
            module_name=module_name,
            module_path=module_path,
            files=files_text,
            summaries=summaries_text,
            public_api=api_text or "None identified",
            dependencies=deps_text or "None",
        )

    def _parse_response(self, response: str) -> Dict[str, str]:
        """Parse LLM response into sections."""
        sections = {}
        current_section = None
        current_content = []

        for line in response.split("\n"):
            line = line.strip()

            # Check for section headers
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
