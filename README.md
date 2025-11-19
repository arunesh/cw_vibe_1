# Codewalk v3

An advanced LLM-based agentic system for deep code understanding, architectural analysis, and implementation planning. Codewalk analyzes codebases at multiple levels of abstraction to answer complex architectural queries and generate detailed implementation plans.

## Features

- **Multi-Level Analysis**: Analyzes code at 5 hierarchical levels (raw code → syntactic → semantic → module → system)
- **Intelligent Chunking**: Smart code chunking preserving semantic boundaries
- **Vector Search**: Semantic code search using embeddings
- **Specialized Agents**: Architecture expert, code analysis, dependency tracking
- **Multiple Languages**: Supports Python, TypeScript, JavaScript (extensible)
- **LLM Powered**: Uses Claude or GPT models for understanding

## Architecture

Codewalk implements a comprehensive system based on the design in `overall_design.md`:

1. **Parsers** (Level 1): AST-based parsing using tree-sitter for extracting symbols, imports, and structure
2. **Semantic Extraction** (Level 2): LLM-generated summaries of code units
3. **Module Analysis** (Level 3): Identifies modules and their architecture
4. **System Architecture** (Level 4): Extracts high-level system design
5. **Chunking**: Intelligent code chunking for retrieval
6. **Storage**: Vector database (ChromaDB) + document store
7. **Retrieval**: Multi-strategy context retrieval
8. **Agents**: Orchestrator and specialized agents for different query types

## Installation

### Requirements

- Python 3.10+
- API keys for Claude (Anthropic) or OpenAI

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Setup Environment

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```
ANTHROPIC_API_KEY=your_key_here
# or
OPENAI_API_KEY=your_key_here
```

### Install Codewalk

```bash
pip install -e .
```

## Usage

### 1. Index a Codebase

First, index your codebase to build the knowledge base:

```bash
codewalk index /path/to/your/codebase --project-name myproject
```

Options:
- `--project-name, -n`: Name for the project (defaults to directory name)
- `--model, -m`: LLM model to use (default: claude-sonnet-4)
- `--data-dir, -d`: Directory for storage (default: ./data)

This will:
1. Parse all source files
2. Generate semantic summaries
3. Analyze module architecture
4. Extract system architecture
5. Create intelligent chunks
6. Store in vector database

### 2. Query the Codebase

After indexing, query your codebase:

```bash
# Single question
codewalk query --project myproject "What is the overall architecture?"

# Interactive mode
codewalk query --project myproject
```

Example questions:
- "What is the overall architecture of this system?"
- "How is authentication implemented?"
- "What design patterns are used?"
- "How does data flow through the user module?"
- "What are the main components and how do they interact?"

## Example

```bash
# Index the Codewalk project itself
codewalk index ./src/codewalk --project-name codewalk

# Query it
codewalk query --project codewalk "Explain the agent architecture"
```

## Project Structure

```
codewalk/
├── src/codewalk/
│   ├── models/          # Data models for all entities
│   ├── llm/             # LLM integration (Claude, OpenAI)
│   ├── parsers/         # AST parsers (Python, TypeScript)
│   ├── extraction/      # Multi-level context extraction
│   ├── chunking/        # Intelligent code chunking
│   ├── storage/         # Storage adapters (vector, document)
│   ├── retrieval/       # Context retrieval system
│   ├── agents/          # Agent ecosystem
│   └── cli/             # Command-line interface
├── tests/               # Test suite
├── overall_design.md    # Complete system design
└── README.md           # This file
```

## Supported Languages

Currently supported:
- Python (.py)
- TypeScript (.ts, .tsx)
- JavaScript (.js, .jsx)

The parser system is extensible - add new parsers in `src/codewalk/parsers/`.

## Configuration

Key configuration options in `.env`:

```bash
# LLM Provider
DEFAULT_LLM_MODEL=claude-sonnet-4  # or gpt-4, claude-opus-4, etc.

# Storage
VECTOR_DB_PATH=./data/vector_db
DOCUMENT_DB_PATH=./data/document_db

# Performance
MAX_WORKERS=4
CHUNK_SIZE=500
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Quality

```bash
# Format code
black src/

# Lint
ruff src/

# Type checking
mypy src/
```

## Implementation Status

✅ Completed:
- Core data models
- LLM integration (Claude, OpenAI)
- AST parsing (Python, TypeScript)
- Multi-level extraction (Levels 1-4)
- Intelligent chunking
- Vector storage (ChromaDB)
- Context retrieval
- Agent ecosystem
- CLI interface

🚧 Future Enhancements:
- Graph database integration (Neo4j)
- More language parsers (Java, Go, Rust)
- Additional agents (Implementation Planner, Impact Analyzer)
- Web UI
- Caching and performance optimizations
- Cross-cutting knowledge extraction (Level 5)

## License

See LICENSE file for details.

## Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines. 
