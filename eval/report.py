# Formats and writes evaluation reports (JSON summary, Markdown tables, and failure logs).
# Separating report formatting keeps eval/run_eval.py focused on running the benchmark.

import json

from src.config import (
    ADVANCED_CHUNKING, CANDIDATES, CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL,
    RERANK_MODEL, RESULTS_FOLDER, RRF_K, SEMANTIC_MAX_CHARS, SEMANTIC_MIN_CHARS,
    SEMANTIC_THRESHOLD, TOP_K,
)


def build_report_data(run_date, num_questions, metrics_by_method):
    """Assemble the complete JSON report dictionary including config settings and metrics."""
    return {
        "date": run_date,
        "num_questions": num_questions,
        "settings": {
            "embed_model": EMBED_MODEL,
            "rerank_model": RERANK_MODEL,
            "top_k": TOP_K,
            "candidates": CANDIDATES,
            "rrf_k": RRF_K,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "semantic_threshold": SEMANTIC_THRESHOLD,
            "semantic_min_chars": SEMANTIC_MIN_CHARS,
            "semantic_max_chars": SEMANTIC_MAX_CHARS,
            "advanced_chunking": ADVANCED_CHUNKING,
        },
        "metrics": metrics_by_method,
    }


def build_table_one_lines(metrics_by_method):
    """Build Markdown table lines comparing Hit@1, Hit@5, MRR, latency, and chunk stats."""
    lines = [
        "| Method | Hit@1 | Hit@5 | MRR | Avg latency ms | Chunks | Avg chunk chars |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, m in metrics_by_method.items():
        lines.append(
            f"| {method} | {m['hit_at_1'] * 100:.1f}% | {m['hit_at_5'] * 100:.1f}% "
            f"| {m['mrr']:.4f} | {m['avg_latency_ms']:.1f} | {m['num_chunks']} | {m['avg_chunk_chars']:.1f} |"
        )
    return lines


def build_table_two_lines(metrics_by_method):
    """Build Markdown table lines splitting Hit@5 by direct vs paraphrased questions."""
    lines = ["| Method | Direct Hit@5 | Paraphrased Hit@5 |", "| --- | ---: | ---: |"]
    for method, m in metrics_by_method.items():
        lines.append(
            f"| {method} | {m['hit_at_5_direct'] * 100:.1f}% | {m['hit_at_5_paraphrased'] * 100:.1f}% |"
        )
    return lines


def build_markdown_report(report_data):
    """Render the complete Markdown benchmark report with both tables and reading notes."""
    s = report_data["settings"]
    settings_line = (
        f"Settings: `embed={s['embed_model']}`, `rerank={s['rerank_model']}`, "
        f"`top_k={s['top_k']}`, `candidates={s['candidates']}`, "
        f"`chunk_size={s['chunk_size']}`, `overlap={s['chunk_overlap']}`, "
        f"`semantic_threshold={s['semantic_threshold']}`"
    )
    lines = [
        "# LexiRAG Retrieval Benchmark Results",
        "",
        f"Date: {report_data['date']} | Questions: {report_data['num_questions']}",
        "",
        settings_line,
        "",
        "## Table 1: Overall Retrieval Performance",
        "",
        *build_table_one_lines(report_data["metrics"]),
        "",
        "## Table 2: Hit@5 by Question Type",
        "",
        *build_table_two_lines(report_data["metrics"]),
        "",
        "## How to read this",
        "- **Hit@1 / Hit@5**: Percentage of questions where the exact evidence appears in the top 1 or top 5 chunks.",
        "- **MRR**: Mean Reciprocal Rank (`1 / rank` of the first hit, averaged across questions); higher means evidence ranks closer to #1.",
        "- **Direct vs Paraphrased**: Direct questions reuse document wording (easier for keywords), while paraphrased questions test semantic understanding.",
        "",
    ]
    return "\n".join(lines)


def write_reports(report_data, failures_by_method, results_dir=RESULTS_FOLDER):
    """Write results.json, results.md, and failures_<method>.json files to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    (results_dir / "results.md").write_text(build_markdown_report(report_data), encoding="utf-8")
    for method, failures in failures_by_method.items():
        (results_dir / f"failures_{method}.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
