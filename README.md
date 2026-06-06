# RAG Anything MCP Server

An MCP (Model Context Protocol) server and small CLI wrapper for indexing
documents into one shared RAGAnything workspace, then querying that workspace
with text or additional multimodal context.

This project uses `raganything` and LightRAG under the hood. The current server
surface is a shared workspace, not one RAG instance per processed directory.

## Features

- Shared local workspace for all indexed documents.
- Directory ingestion for PDF, Word, PowerPoint, text, Markdown, legacy `.ppt`,
  and `.rtf` files.
- Single-document ingestion.
- Text queries and multimodal-context queries.
- Workspace status inspection.
- Document-ingestion check by file name.
- Explicit destructive cleanup command guarded by confirmation.

## Requirements

- Python 3.12 or newer.
- `uv` for dependency installation.
- `OPENAI_API_KEY` in the environment.
- NVIDIA/CUDA environment for document parsing. The current implementation calls
  MinerU with `device="cuda:0"` and the project pins PyTorch packages from the
  `pytorch-cu128` index.

## Important Caveats

- `RAG_ANYTHING_WORKING_DIR` defaults to
  `~/.rag_anything/shared_workspace`.
- `RAG_ANYTHING_OUTPUT_DIR` defaults to `~/.rag_anything/output`.
- `OPENAI_API_KEY` is read from the environment at process startup.
- `RAG_ANYTHING_LLM_MODEL` defaults to `gpt-4o-mini`.
- `RAG_ANYTHING_IMAGE_MODEL` defaults to `gpt-4.1`.
- `RAG_ANYTHING_EMBEDDING_MODEL` defaults to `text-embedding-3-large`.
- Image, table, and equation processing are currently enabled in code when the
  shared RAG instance is created.
- MinerU parsing currently uses `lang="en"` and `device="cuda:0"`.
- Duplicate-ingestion detection compares processed documents by base file name,
  so two different paths ending in the same name, such as `paper.pdf`, can
  collide.

## Setup

```bash
uv sync
export OPENAI_API_KEY="your-openai-api-key"
```

PowerShell:

```powershell
uv sync
$env:OPENAI_API_KEY = "your-openai-api-key"
```

## Run the MCP Server

The Typer app uses `no_args_is_help=True`, so `python main.py` prints help. Use
the `run` subcommand to start the MCP server:

```bash
python main.py run
```

See `mcp_config.example.json` for a placeholder MCP client configuration.

## CLI Usage

The same operations are exposed under `python main.py cli`.

```bash
python main.py cli process-directory /path/to/documents
python main.py cli process-single-document /path/to/file.pdf --parse-method auto
python main.py cli check-doc /path/to/file.pdf
python main.py cli query "What are the main findings?" --mode hybrid
python main.py cli workspace-info
python main.py cli clear-all-data --yes
```

For multimodal queries, pass JSON directly or load it from a file with `@`:

```bash
python main.py cli query-mm "Compare this table with the indexed documents" \
  --content '[{"type":"table","table_data":"Method,Accuracy\nRAGAnything,95.2%","table_caption":"Example results"}]'

python main.py cli query-mm "Explain this equation in context" \
  --content @multimodal_content.json
```

## MCP Tools

### `process_directory`

Indexes matching files from a directory into the shared workspace.

Parameters:

- `directory_path`: directory to scan.
- `file_extensions`: optional list of extensions. Defaults to
  `.pdf`, `.docx`, `.pptx`, `.txt`, `.md`, `.ppt`, and `.rtf`.
- `recursive`: whether to recurse into subdirectories. Defaults to `true`.
- `max_workers`: worker count passed to `process_folder_complete`. Defaults to
  `4`.

Notes:

- The OpenAI API key is not a tool parameter. It comes from `OPENAI_API_KEY`.
- Working and output directories are not tool parameters. They come from
  `RAG_ANYTHING_WORKING_DIR` and `RAG_ANYTHING_OUTPUT_DIR`.

### `process_single_document`

Indexes one document into the shared workspace.

Parameters:

- `file_path`: file to process.
- `parse_method`: MinerU parse method. Valid values are `auto`, `ocr`, and
  `txt`. Defaults to `auto`.

### `check_doc_ingested`

Checks whether a file appears to have been processed already.

Parameters:

- `file_path`: file to check.

The check currently compares the target file name against processed document
file names in LightRAG status storage.

### `query_workspace`

Runs a text query against the shared workspace.

Parameters:

- `query`: question to ask.
- `mode`: one of `local`, `global`, `hybrid`, `naive`, `mix`, or `bypass`.
  Defaults to `hybrid`.

### `query_with_multimodal`

Runs a query with additional multimodal context, such as table or equation
payloads, against the shared workspace.

Parameters:

- `query`: question to ask.
- `multimodal_content`: list of multimodal content dictionaries.
- `mode`: one of `local`, `global`, `hybrid`, `naive`, `mix`, or `bypass`.
  Defaults to `hybrid`.

Example `multimodal_content`:

```json
[
  {
    "type": "table",
    "table_data": "Method,Accuracy\nRAGAnything,95.2%\nBaseline,87.3%",
    "table_caption": "Performance comparison"
  },
  {
    "type": "equation",
    "latex": "P(d|q) = \\frac{P(q|d) \\cdot P(d)}{P(q)}",
    "equation_caption": "Document relevance probability"
  }
]
```

### `get_workspace_info`

Returns configuration information for the shared RAGAnything workspace.

### `clear_all_data`

Deletes all files under `SHARED_WORKDIR` and `OUTPUT_DIR`, then recreates the
empty directories.

Parameters:

- `confirm`: must be `true`.

CLI equivalent:

```bash
python main.py cli clear-all-data --yes
```

## Query Modes

- `hybrid`: combined local and global retrieval.
- `local`: local context and entity relationships.
- `global`: broader document-level search.
- `naive`: simple keyword-style retrieval.
- `mix`: mixed retrieval strategy.
- `bypass`: bypass mode supported by LightRAG.

## Supported File Extensions

The default directory ingestion extensions are:

- `.pdf`
- `.docx`
- `.pptx`
- `.txt`
- `.md`
- `.ppt`
- `.rtf`

Additional formats may work through `raganything` when passed explicitly.

## Manual Demo

`examples/manual_demo.py` is a standalone demonstration script. It is not wired
to pytest and assumes a local sample file at `files/paper.pdf`.

## License

This project is licensed under the terms in `LICENSE`.
