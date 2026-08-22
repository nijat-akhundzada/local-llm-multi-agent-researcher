# LangChain Multi-Agent Research System

A research pipeline that searches the web, extracts content from several sources,
asks a local Ollama model to write a cited report, and runs an editorial pass.

The web stages are deterministic: URLs move through the program as structured
data instead of relying on an LLM to repeat them correctly. This fixes the
failure where the reader received a prose summary but no URL to open.

## How it works

1. `search_web` retrieves normalized titles, URLs, and snippets from DuckDuckGo.
2. `collect_sources` scrapes each URL and records failures without stopping other
   sources.
3. The writer receives complete, URL-labelled evidence and creates a report.
4. The critic reviews the report for evidence, citations, balance, and clarity.

The returned state contains the topic, sources, report, and editorial feedback,
so the pipeline can also be imported by another Python application.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- An internet connection for search and page downloads

## Setup and run

```bash
uv sync
ollama pull gemma4:e2b
cp .env.example .env
uv run main.py "The impact of AI on the job market in 2026"
```

Read a different number of search results with `--sources`:

```bash
uv run main.py "How is AI changing software development?" --sources 5
```

Use `.env` to select another local model or Ollama server:

```dotenv
OLLAMA_MODEL=gemma4:e2b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_NUM_PREDICT=4096
```

## Development checks

```bash
uv run ruff check .
uv run ruff format --check .
```

## Project layout

```text
main.py                    CLI entry point
src/agents/agents.py       Ollama writer and critic chains
src/pipelines/pipeline.py  Typed orchestration and research state
src/tools/tools.py         Search and article extraction
```

## Packages

- **langchain** provides prompt templates and runnable chain composition.
- **langchain-ollama** connects the chains to a locally running Ollama model.
- **ddgs** returns web-search results from DuckDuckGo.
- **requests** downloads pages with timeouts and HTTP error handling.
- **trafilatura** performs the primary article-text extraction.
- **readability-lxml** extracts the main document when Trafilatura cannot.
- **beautifulsoup4** supplies the final HTML-to-text fallback.
- **lxml** is the HTML/XML engine used by the extraction stack.
- **python-dotenv** loads optional Ollama settings from `.env`.
- **ruff** is the development linter and formatter checker.

## Limitations

Search engines and websites can rate-limit or block automated access. If a page
cannot be read, the pipeline preserves its search snippet and records the error,
but snippet-only evidence is less reliable. Generated reports can still contain
mistakes; verify important claims against their linked sources.

Reasoning mode is disabled for the writer and critic because these stages need a
final answer in the model's content channel. The pipeline raises a clear error if
Ollama returns an empty response or reaches its generation limit instead of
sending incomplete content to the next stage. The pipeline limits the evidence
sent to the model, asks for concise output, and uses explicit report/review stop
markers so thinking-capable models terminate reliably.
