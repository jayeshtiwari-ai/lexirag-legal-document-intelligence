# Exposes the LexiRAG legal document retriever over the Model Context Protocol (MCP) via stdio.
# Allows desktop AI clients like Claude Desktop to list and search the indexed legal documents.

import logging
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

# Add the project root to sys.path so "from src import ..." works regardless of launch cwd.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import METHODS, TOP_K
from src.loader import load_documents
from src.pipeline import build_pipeline, retrieve

# Never write logs to stdout because MCP stdio transport uses stdout for JSON-RPC messages.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("lexirag-mcp")

# In mcp 2.x, FastMCP was renamed to MCPServer; default transport in run() is stdio.
mcp = MCPServer("lexirag")

# Lazy cache so importing this module never loads embedding or reranker models.
_pipeline = None


def get_pipeline():
    """Load and cache the retrieval pipeline on the first search tool call."""
    global _pipeline
    if _pipeline is None:
        logger.info("Loading LexiRAG retrieval pipeline...")
        _pipeline = build_pipeline(rebuild=False)
    return _pipeline


def format_results(results):
    """Format retrieved result dicts into readable ranked blocks separated by '---'."""
    if not results:
        return "No matching chunks found."
    blocks = []
    for rank, item in enumerate(results, start=1):
        header = f"[{rank}] source={item['source']} score={item['score']}"
        blocks.append(f"{header}\n{item['text']}")
    return "\n---\n".join(blocks)


def run_search(query, method="rerank", k=TOP_K):
    """Validate inputs, clamp k to 1..10, run retrieval, and return formatted results."""
    if not query or not query.strip():
        return "Please provide a non-empty search query."
    if method not in METHODS:
        return f"Unknown method '{method}'. Valid methods: {', '.join(METHODS)}."

    # Clamp k between 1 and 10 so clients cannot request zero or huge result sets.
    clamped_k = max(1, min(10, int(k)))
    results = retrieve(get_pipeline(), method, query, k=clamped_k)
    return format_results(results)


def list_docs():
    """Return the filenames and character counts of all cleaned documents in DOCS_FOLDER."""
    docs = load_documents()
    lines = [f"- {doc['source']}: {len(doc['text'])} chars" for doc in docs]
    return "\n".join(lines)


@mcp.tool()
def search_documents(query: str, method: str = "rerank", k: int = TOP_K) -> str:
    """Search Indian legal documents (DPDP Act 2023, IT Act 2000, BNS 2023, RTI CIC judgments) for relevant passages.

    Use this tool whenever the user asks a legal question about these statutes or cases.
    """
    return run_search(query, method, k)


@mcp.tool()
def list_documents() -> str:
    """List the available cleaned legal text files and their character counts.

    Use this tool to see which legal statutes and case compilations are indexed before searching.
    """
    return list_docs()


if __name__ == "__main__":
    mcp.run()
