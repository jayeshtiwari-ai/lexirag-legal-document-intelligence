# Central configuration for all paths, model names, chunking sizes, and benchmark thresholds.
# Keeping every setting here gives the whole project one source of truth and avoids hard-coded values.

from pathlib import Path

# Resolve the project root from this file's location so paths work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder containing original input PDFs.
RAW_FOLDER = PROJECT_ROOT / "data" / "raw"
# Folder containing cleaned plain-text documents.
DOCS_FOLDER = PROJECT_ROOT / "data" / "docs"
# JSON file storing the benchmark evaluation questions.
QUESTIONS_FILE = PROJECT_ROOT / "data" / "questions.json"
# Directory where ChromaDB persists its vector index.
CHROMA_FOLDER = PROJECT_ROOT / "chroma_db"
# Directory where evaluation reports and metrics are saved.
RESULTS_FOLDER = PROJECT_ROOT / "results"

# Hugging Face model used to turn text chunks and queries into embeddings.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Cross-encoder model used to rerank candidate chunks for higher precision.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Current free-tier Gemini Flash model used for optional cited answer generation.
LLM_MODEL = "gemini-3.6-flash"

# Maximum character length of each chunk in the simple chunker.
CHUNK_SIZE = 500
# Number of overlapping characters between consecutive simple chunks.
CHUNK_OVERLAP = 50

# Start a new chunk when neighbour-sentence similarity is below this value.
SEMANTIC_THRESHOLD = 0.4
# Minimum character length before a semantic chunk is allowed to split.
SEMANTIC_MIN_CHARS = 200
# The embedding model reads only about 256 tokens, roughly 1000 characters, so chunks must stay below that or the end is silently ignored.
SEMANTIC_MAX_CHARS = 800

# Number of final retrieved chunks returned for each query.
TOP_K = 5
# Number of initial candidate chunks fetched before fusion or reranking.
CANDIDATES = 20
# Reciprocal Rank Fusion smoothing constant for combining dense and BM25 rankings.
RRF_K = 60

# Chunking strategy used by the hybrid and rerank retrieval methods.
ADVANCED_CHUNKING = "semantic"
# Ordered list of retrieval strategies compared in the benchmark.
METHODS = ["simple", "semantic", "hybrid", "rerank"]

# Minimum number of evaluation questions required to run the benchmark.
MIN_QUESTIONS = 50
# Retrieval method checked by the CI quality gate.
GATED_METHOD = "rerank"
# Minimum hit rate required for GATED_METHOD to pass the quality gate.
MIN_HIT_RATE = 0.73
# With 50 questions, one question = 0.02, so 0.04 tolerates 2 questions.
MAX_ALLOWED_DROP = 0.04
