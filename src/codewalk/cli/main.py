"""CLI interface for Codewalk."""

import os
import sys
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from codewalk.agents import OrchestratorAgent
from codewalk.chunking import IntelligentChunker
from codewalk.extraction import ModuleExtractor, SemanticExtractor, SystemExtractor
from codewalk.llm import LlmModel, LlmModelType
from codewalk.parsers import get_global_registry
from codewalk.retrieval import ContextRetriever
from codewalk.storage import ChromaVectorStore, JsonDocumentStore

console = Console()


@click.group()
def cli() -> None:
    """Codewalk - LLM-Based Agentic Code Understanding System"""
    pass


@cli.command()
@click.argument("codebase_path", type=click.Path(exists=True))
@click.option(
    "--project-name",
    "-n",
    default=None,
    help="Project name (defaults to directory name)",
)
@click.option(
    "--model",
    "-m",
    default="claude-sonnet-4",
    help="LLM model to use",
)
@click.option(
    "--data-dir",
    "-d",
    default="./data",
    help="Data directory for storage",
)
def index(
    codebase_path: str,
    project_name: Optional[str],
    model: str,
    data_dir: str,
) -> None:
    """Index a codebase for analysis."""
    console.print("\n[bold blue]Codewalk - Indexing Codebase[/bold blue]\n")

    codebase_path = Path(codebase_path).resolve()
    if not project_name:
        project_name = codebase_path.name

    console.print(f"Project: [green]{project_name}[/green]")
    console.print(f"Path: [green]{codebase_path}[/green]")
    console.print(f"Model: [green]{model}[/green]\n")

    try:
        # Initialize LLM
        console.print("[yellow]Initializing LLM...[/yellow]")
        llm = _get_llm_model(model)

        # Initialize storage
        console.print("[yellow]Initializing storage...[/yellow]")
        vector_store = ChromaVectorStore(
            persist_directory=f"{data_dir}/vector_db",
            collection_name=project_name,
        )
        doc_store = JsonDocumentStore(storage_dir=f"{data_dir}/document_db")

        # Parse files
        console.print("\n[yellow]Step 1: Parsing source files...[/yellow]")
        file_structures = {}
        code_contents = {}
        parser_registry = get_global_registry()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Parsing files...", total=None)

            for file_path in _find_source_files(codebase_path):
                try:
                    file_structure = parser_registry.parse_file(str(file_path))
                    if file_structure:
                        rel_path = str(file_path.relative_to(codebase_path))
                        file_structures[rel_path] = file_structure

                        # Store code content
                        with open(file_path, "r", encoding="utf-8") as f:
                            code_contents[rel_path] = f.read()

                        progress.update(
                            task,
                            description=f"Parsed {len(file_structures)} files...",
                        )
                except Exception as e:
                    console.print(f"[red]Error parsing {file_path}: {e}[/red]")

        console.print(f"[green]✓ Parsed {len(file_structures)} files[/green]\n")

        # Generate semantic summaries
        console.print("[yellow]Step 2: Generating semantic summaries...[/yellow]")
        semantic_summaries = {}
        semantic_extractor = SemanticExtractor(llm)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Generating summaries...", total=len(file_structures))

            for file_path, file_struct in list(file_structures.items())[:20]:  # Limit for demo
                try:
                    summary = semantic_extractor.generate_summary(
                        file_struct,
                        code_contents[file_path],
                    )
                    semantic_summaries[file_path] = summary
                    progress.advance(task)
                except Exception as e:
                    console.print(f"[red]Error summarizing {file_path}: {e}[/red]")
                    progress.advance(task)

        console.print(f"[green]✓ Generated {len(semantic_summaries)} summaries[/green]\n")

        # Extract modules
        console.print("[yellow]Step 3: Analyzing module architecture...[/yellow]")
        module_extractor = ModuleExtractor(llm)
        modules = module_extractor.extract_modules(file_structures, semantic_summaries)
        console.print(f"[green]✓ Identified {len(modules)} modules[/green]\n")

        # Extract system architecture
        console.print("[yellow]Step 4: Extracting system architecture...[/yellow]")
        system_extractor = SystemExtractor(llm)
        system = system_extractor.extract_system_architecture(
            project_name,
            file_structures,
            modules,
        )
        console.print(f"[green]✓ Extracted system architecture[/green]\n")

        # Create chunks
        console.print("[yellow]Step 5: Creating intelligent chunks...[/yellow]")
        chunker = IntelligentChunker()
        chunks = chunker.create_chunks(
            file_structures,
            semantic_summaries,
            modules,
            system,
            code_contents,
        )
        console.print(f"[green]✓ Created {len(chunks)} chunks[/green]\n")

        # Store in vector database
        console.print("[yellow]Step 6: Storing in vector database...[/yellow]")
        vector_store.add_chunks(chunks)
        console.print(f"[green]✓ Stored chunks in vector database[/green]\n")

        # Store metadata
        doc_store.save(
            f"{project_name}_metadata",
            {
                "project_name": project_name,
                "codebase_path": str(codebase_path),
                "num_files": len(file_structures),
                "num_modules": len(modules),
                "num_chunks": len(chunks),
            },
        )

        console.print(f"\n[bold green]✓ Indexing complete![/bold green]\n")
        console.print(f"To query the codebase, run:")
        console.print(f"  [cyan]codewalk query --project {project_name}[/cyan]\n")

    except Exception as e:
        console.print(f"\n[bold red]Error: {e}[/bold red]\n")
        raise


@cli.command()
@click.option(
    "--project",
    "-p",
    default="codewalk",
    help="Project name to query",
)
@click.option(
    "--model",
    "-m",
    default="claude-sonnet-4",
    help="LLM model to use",
)
@click.option(
    "--data-dir",
    "-d",
    default="./data",
    help="Data directory for storage",
)
@click.argument("question", required=False)
def query(
    project: str,
    model: str,
    data_dir: str,
    question: Optional[str],
) -> None:
    """Query the indexed codebase."""
    console.print("\n[bold blue]Codewalk - Query Interface[/bold blue]\n")

    try:
        # Initialize components
        console.print("[yellow]Initializing...[/yellow]")
        llm = _get_llm_model(model)
        vector_store = ChromaVectorStore(
            persist_directory=f"{data_dir}/vector_db",
            collection_name=project,
        )
        retriever = ContextRetriever(vector_store)
        orchestrator = OrchestratorAgent(llm, retriever)

        console.print("[green]✓ Ready![/green]\n")

        # Handle single question or interactive mode
        if question:
            _process_question(orchestrator, question)
        else:
            _interactive_mode(orchestrator)

    except Exception as e:
        console.print(f"\n[bold red]Error: {e}[/bold red]\n")
        raise


def _process_question(orchestrator: OrchestratorAgent, question: str) -> None:
    """Process a single question."""
    console.print(f"[bold]Question:[/bold] {question}\n")

    with console.status("[yellow]Analyzing...[/yellow]"):
        response = orchestrator.process_query(question)

    console.print("[bold]Answer:[/bold]\n")
    console.print(Markdown(response.answer))
    console.print(f"\n[dim]Confidence: {response.confidence:.2f} | "
                 f"Time: {response.processing_time_ms:.0f}ms | "
                 f"Agent: {response.agent_used}[/dim]\n")


def _interactive_mode(orchestrator: OrchestratorAgent) -> None:
    """Run in interactive mode."""
    console.print("[bold cyan]Interactive Mode[/bold cyan]")
    console.print("Type your questions or 'exit' to quit.\n")

    while True:
        try:
            question = console.input("[bold green]You:[/bold green] ")

            if question.lower() in ["exit", "quit", "q"]:
                console.print("\n[yellow]Goodbye![/yellow]\n")
                break

            if not question.strip():
                continue

            console.print()
            _process_question(orchestrator, question)

        except KeyboardInterrupt:
            console.print("\n\n[yellow]Goodbye![/yellow]\n")
            break
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]\n")


def _get_llm_model(model_name: str) -> LlmModel:
    """Get LLM model by name."""
    model_map = {
        "claude-opus-4": LlmModelType.CLAUDE_OPUS_4,
        "claude-sonnet-4": LlmModelType.CLAUDE_SONNET_4,
        "claude-haiku-4": LlmModelType.CLAUDE_HAIKU_4,
        "gpt-4": LlmModelType.GPT_4,
        "gpt-4-turbo": LlmModelType.GPT_4_TURBO,
        "gpt-3.5-turbo": LlmModelType.GPT_35_TURBO,
    }

    model_type = model_map.get(model_name)
    if not model_type:
        raise ValueError(f"Unknown model: {model_name}")

    return LlmModel(model=model_type)


def _find_source_files(directory: Path) -> list[Path]:
    """Find all source files in a directory."""
    parser_registry = get_global_registry()
    extensions = parser_registry.get_supported_extensions()

    source_files = []
    exclude_dirs = {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        ".egg-info",
    }

    for ext in extensions:
        for file_path in directory.rglob(f"*{ext}"):
            # Skip excluded directories
            if any(excluded in file_path.parts for excluded in exclude_dirs):
                continue
            source_files.append(file_path)

    return source_files


if __name__ == "__main__":
    cli()
