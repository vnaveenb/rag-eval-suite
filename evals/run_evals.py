#!/usr/bin/env python3
"""
Run RAGAS evaluation against the sample QA dataset.

Usage:
    python -m evals.run_evals
    python -m evals.run_evals --dataset evals/datasets/sample_qa.json
    python -m evals.run_evals --ingest evals/sample_doc.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.config import get_config
from src.pipeline import RAGPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAGAS evaluation runner")
    p.add_argument("--dataset", default="evals/datasets/sample_qa.json")
    p.add_argument("--ingest", default=None, help="Path to a .txt file to index before eval")
    p.add_argument("--config", default="config.yaml")
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    cfg = get_config(args.config)
    pipeline = RAGPipeline(cfg)

    print(f"\n{'='*55}")
    print(f"  RAG Eval — model: {cfg.llm.model}")
    print(f"  Embedding: {cfg.embeddings.model}")
    print(f"{'='*55}\n")

    # Optionally ingest a document first
    if args.ingest:
        doc_path = Path(args.ingest)
        if not doc_path.exists():
            print(f"ERROR: {doc_path} not found.")
            sys.exit(1)
        print(f"Indexing {doc_path}...")
        n = pipeline.ingest(doc_path.read_text(encoding="utf-8"), source=doc_path.name)
        print(f"Indexed {n} chunks.\n")

    # Auto-ingest sample doc if index is empty
    if pipeline.doc_count() == 0:
        sample = Path(__file__).parent / "sample_doc.txt"
        if sample.exists():
            print(f"Index is empty — auto-indexing {sample.name}...")
            n = pipeline.ingest(sample.read_text(encoding="utf-8"), source=sample.name)
            print(f"Indexed {n} chunks.\n")
        else:
            print("ERROR: No documents indexed. Use --ingest <file> or POST to /ingest first.")
            sys.exit(1)

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
        sys.exit(1)

    qa_pairs: list[dict] = json.loads(dataset_path.read_text())
    print(f"Running {len(qa_pairs)} questions...\n")

    rows: dict[str, list] = {
        "question": [], "answer": [], "contexts": [], "ground_truth": []
    }

    for i, qa in enumerate(qa_pairs, 1):
        q = qa["question"]
        print(f"  [{i:02d}/{len(qa_pairs)}] {q[:65]}{'...' if len(q) > 65 else ''}")
        result = pipeline.query(q)
        rows["question"].append(q)
        rows["answer"].append(result.answer)
        rows["contexts"].append([s.text for s in result.sources])
        rows["ground_truth"].append(qa["ground_truth"])

    print("\nScoring with RAGAS...\n")
    ds = Dataset.from_dict(rows)
    scores = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    print(f"\n{'='*55}")
    print("  RAGAS RESULTS")
    print(f"{'='*55}")
    metric_map = {
        "faithfulness":      "Faithfulness     ",
        "answer_relevancy":  "Answer Relevancy ",
        "context_precision": "Context Precision",
        "context_recall":    "Context Recall   ",
    }
    total = 0.0
    for key, label in metric_map.items():
        val = scores.get(key, 0.0)
        total += val
        bar = "█" * int(val * 30)
        print(f"  {label}  {val:.4f}  {bar}")

    avg = total / len(metric_map)
    print(f"{'─'*55}")
    print(f"  Overall Average          {avg:.4f}")
    print(f"{'='*55}\n")
    print(f"Model: {cfg.llm.model} | Chunks: {pipeline.doc_count()} | Questions: {len(qa_pairs)}")


if __name__ == "__main__":
    run(parse_args())
