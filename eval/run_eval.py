# Runs the 50-question retrieval benchmark across all 4 methods, writes reports, and enforces the quality gate.
# Each step is isolated in one small function for clarity, reproducibility, and CI integration.

import argparse
from datetime import datetime
import json
import sys
import time

from eval.metrics import first_hit_rank, hit_rate, mrr
from eval.report import build_report_data, build_table_one_lines, write_reports
from src.config import (
    ADVANCED_CHUNKING, GATED_METHOD, MAX_ALLOWED_DROP, METHODS,
    MIN_HIT_RATE, QUESTIONS_FILE, RESULTS_FOLDER, TOP_K,
)
from src.pipeline import build_pipeline, retrieve


def init_pipeline():
    """Rebuild all indexes from scratch so benchmark numbers are fully reproducible."""
    print("Building pipeline...")
    return build_pipeline(rebuild=True)


def load_questions():
    """Load evaluation questions from QUESTIONS_FILE and fail if missing or empty."""
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"Questions file not found: {QUESTIONS_FILE}")
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if not questions:
        raise ValueError(f"Questions file is empty: {QUESTIONS_FILE}")
    return questions


def evaluate_method(pipeline, method, questions):
    """Warm up and run one retrieval method on all questions, returning ranks, latencies, and misses."""
    # Warm-up call loads model weights so cold-start time does not skew per-query latency.
    retrieve(pipeline, method, questions[0]["question"], TOP_K)

    ranks, latencies_ms, failures = [], [], []
    for q in questions:
        start = time.perf_counter()
        results = retrieve(pipeline, method, q["question"], TOP_K)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

        rank = first_hit_rank(results, q)
        ranks.append(rank)
        if rank is None:
            failures.append({
                "id": q["id"],
                "question": q["question"],
                "type": q["type"],
                "expected_source": q["source_file"],
                "evidence": q["evidence"],
                "top_3": [{"source": r["source"], "text": r["text"][:150]} for r in results[:3]],
            })
    return ranks, latencies_ms, failures


def summarize_method(pipeline, method, questions, ranks, latencies_ms):
    """Compute Hit@1, Hit@5, MRR, latency, type breakdowns, and chunk stats for one method."""
    direct_ranks = [r for q, r in zip(questions, ranks) if q["type"] == "direct"]
    para_ranks = [r for q, r in zip(questions, ranks) if q["type"] == "paraphrased"]
    chunk_key = method if method in ("simple", "semantic") else ADVANCED_CHUNKING
    chunks = pipeline["chunks"][chunk_key]
    return {
        "hit_at_1": round(hit_rate(ranks, 1), 4),
        "hit_at_5": round(hit_rate(ranks, TOP_K), 4),
        "mrr": round(mrr(ranks, TOP_K), 4),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "hit_at_5_direct": round(hit_rate(direct_ranks, TOP_K), 4) if direct_ranks else 0.0,
        "hit_at_5_paraphrased": round(hit_rate(para_ranks, TOP_K), 4) if para_ranks else 0.0,
        "num_chunks": len(chunks),
        "avg_chunk_chars": round(sum(len(c["text"]) for c in chunks) / len(chunks), 1),
    }


def write_baseline(metrics_by_method, run_date, results_dir=RESULTS_FOLDER):
    """Save Hit@5 scores for all methods and the run date to results/baseline.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    baseline = {
        "date": run_date,
        "hit_at_5": {method: metrics_by_method[method]["hit_at_5"] for method in METHODS},
    }
    (results_dir / "baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")


def check_gate(metrics_by_method, results_dir=RESULTS_FOLDER):
    """Validate GATED_METHOD Hit@5 against MIN_HIT_RATE and optional baseline.json; return True if passed."""
    gated_hit = metrics_by_method[GATED_METHOD]["hit_at_5"]
    simple_hit = metrics_by_method["simple"]["hit_at_5"]
    if gated_hit < simple_hit:
        print(f"WARNING: {GATED_METHOD} Hit@5 {gated_hit:.2f} is lower than simple Hit@5 {simple_hit:.2f}")

    if gated_hit < MIN_HIT_RATE:
        print(f"GATE FAILED: {GATED_METHOD} Hit@5 {gated_hit:.2f} is below minimum {MIN_HIT_RATE:.2f}")
        return False

    baseline_path = results_dir / "baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        hit_map = baseline.get("hit_at_5", {})
        if GATED_METHOD not in hit_map:
            raise ValueError(f"Baseline file {baseline_path} is missing entry for '{GATED_METHOD}'.")
        base_hit = hit_map[GATED_METHOD]
        if gated_hit < base_hit - MAX_ALLOWED_DROP:
            print(f"GATE FAILED: {GATED_METHOD} Hit@5 {gated_hit:.2f} dropped below baseline {base_hit:.2f} - {MAX_ALLOWED_DROP:.2f}")
            return False

    print("GATE PASSED")
    return True


def main():
    """Run the full benchmark, write reports, optionally save baseline, and run the quality gate."""
    parser = argparse.ArgumentParser(description="Evaluate all retrieval methods on the benchmark.")
    parser.add_argument("--no-gate", action="store_true", help="Write reports without failing the gate.")
    parser.add_argument("--update-baseline", action="store_true", help="Save Hit@5 scores to results/baseline.json.")
    args = parser.parse_args()

    pipeline = init_pipeline()
    questions = load_questions()
    run_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metrics_by_method, failures_by_method = {}, {}

    for method in METHODS:
        ranks, latencies, failures = evaluate_method(pipeline, method, questions)
        metrics_by_method[method] = summarize_method(pipeline, method, questions, ranks, latencies)
        failures_by_method[method] = failures

    report_data = build_report_data(run_date, len(questions), metrics_by_method)
    write_reports(report_data, failures_by_method)
    print("\n" + "\n".join(build_table_one_lines(metrics_by_method)) + "\n")

    if args.update_baseline:
        write_baseline(metrics_by_method, run_date)
    if not args.no_gate and not check_gate(metrics_by_method):
        sys.exit(1)


if __name__ == "__main__":
    main()
