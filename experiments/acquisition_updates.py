"""V2 active acquisition and verified typed-update experiment.

This runner is deliberately downstream of the frozen V2 validation detector:
the acquisition trigger is the train-ID operating threshold, and retrieval uses
only real held-out evidence supplied by the dataset adapters/candidate stores.
It never fits or substitutes an OOD detector.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from fever_external_acquisition_run import (
    add_graph_bridge_scores,
    bm25_sentence_rerank,
    graph_bridge_rerank,
    load_page_store,
    normalized_row_values,
    read_jsonl,
    sentence_pool,
    top_sentences,
)
from garden_architectures import AcquiredEvidence, TypedDualIndex
from garden_dataset_adapters import load_extension_bundle
from garden_protocol import EdgeLayer, ProtocolEdge


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
DATASET_TAG = "2wikimultihopqa-fever-hotpotqa-iirc-locomo-longmemeval-multihoprag-musique-scifact"
PROTOCOL_VERSION = "reliability-gated-v2-uniform-train-only-schema-adapter"
SCORE_PATH = OUT_DIR / f"garden_reliability_gated_{DATASET_TAG}_policy-shared-adapter_scores.csv"
OPERATING_PATH = OUT_DIR / f"garden_reliability_gated_{DATASET_TAG}_v2-adapter-operating_operating.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def protocol_inputs(dataset: str) -> tuple[dict[str, dict[str, str]], float]:
    scores = [row for row in read_csv(SCORE_PATH) if row["dataset"] == dataset]
    operating = [row for row in read_csv(OPERATING_PATH) if row["dataset"] == dataset]
    if not scores or len(operating) != 1:
        raise ValueError(f"Incomplete V2 inputs for {dataset}: scores={len(scores)} operating={len(operating)}")
    op = operating[0]
    if op["threshold_source"] != "train-id-quantile" or float(op["train_id_quantile"]) != 0.95:
        raise ValueError(f"{dataset} is not using the approved train-ID 95% threshold")
    by_id = {row["query_id"]: row for row in scores}
    if len(by_id) != len(scores):
        raise ValueError(f"Duplicate V2 query IDs for {dataset}")
    return by_id, float(op["threshold"])


def fever_resources(bundle):
    candidate_path = ROOT / str(bundle.metadata["candidate_cache"])
    page_path = ROOT / str(bundle.metadata["page_store"])
    candidates = {str(row["id"]): row for row in read_jsonl(candidate_path)}
    return candidates, load_page_store(page_path)


def scifact_pools(record, bundle, pool_size: int):
    cited = {str(item) for item in record.metadata.get("cited_doc_ids", ())}
    gold_docs = {str(item) for item in record.metadata.get("gold_doc_ids", ())}
    if not cited:
        cited = gold_docs
    memory_ids = set(bundle.metadata["memory_node_ids"])
    rows = []
    for node_id, node in bundle.nodes.items():
        if node.get("node_kind") != "sentence" or str(node.get("doc_id", "")) not in cited:
            continue
        text = str(node.get("text", ""))
        if not text:
            continue
        rows.append(
            {
                "node_id": node_id,
                "page_id": str(node["doc_id"]),
                "sentence_id": int(node["sentence_id"]),
                "text": text,
                "lexical_score": 0.0,
                "trace_score": 0.0,
                "page_score": 1.0,
                "title_cover": 0.0,
                "rank_prior": 1.0,
            }
        )
    if not rows:
        raise ValueError(f"SciFact query {record.record_id} has no real cited-document sentence candidates")
    # Reuse the established lexical scorer over the exact cited-document page store.
    page_store = {}
    for doc_id in cited:
        page_store[doc_id] = {
            "id": doc_id,
            "title": doc_id,
            "lines": "\n".join(
                f"{row['sentence_id']}\t{row['text']}" for row in rows if row["page_id"] == doc_id
            ),
        }
    scored = sentence_pool(record.query, [(doc_id, 1.0) for doc_id in sorted(cited)], page_store, pool_size)
    for row in scored:
        row["node_id"] = f"scifact-sentence::{row['page_id']}::{row['sentence_id']}"
    memory = [row for row in scored if row["node_id"] in memory_ids]
    external = [row for row in scored if row["node_id"] not in memory_ids]
    return memory, external


def candidate_pools(dataset: str, record, resources, pool_size: int):
    if dataset == "fever":
        candidates, page_store = resources
        row = candidates.get(record.record_id)
        if row is None:
            raise ValueError(f"FEVER candidate cache lacks claim {record.record_id}")
        memory = sentence_pool(record.query, row["memory_pages"], page_store, pool_size)
        external = sentence_pool(record.query, row["external_pages"], page_store, pool_size)
        for item in memory + external:
            item["node_id"] = f"fever-sentence::{item['page_id']}::{item['sentence_id']}"
        return memory, external
    if dataset == "scifact":
        return scifact_pools(record, resources, pool_size)
    raise ValueError(f"No approved natural external-evidence acquisition adapter for {dataset}")


def unified_acquisition_rerank(query: str, external, memory, budget: int):
    """One dataset-independent reranker: graph bridge plus exact-term evidence fit."""
    if not external:
        return []
    bm25_sentence_rerank(external, query, len(external))
    add_graph_bridge_scores(query, external, memory)
    graph_values = normalized_row_values(external, "graph_bridge_score")
    bm25_values = normalized_row_values(external, "bm25_score")
    for row, graph_score, bm25_score in zip(external, graph_values, bm25_values):
        row["v2_acquisition_score"] = 0.65 * graph_score + 0.35 * bm25_score
    return top_sentences(external, "v2_acquisition_score", budget)


def encode(model, texts: list[str]) -> np.ndarray:
    values = model.encode(texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(values, dtype=np.float32)


def cached_encode(model, texts: list[str], cache: dict[str, np.ndarray]) -> np.ndarray:
    missing = list(dict.fromkeys(text for text in texts if text not in cache))
    if missing:
        values = encode(model, missing)
        cache.update(zip(missing, values))
    return np.vstack([cache[text] for text in texts])


def update_with_rows(record, memory_rows, acquired_rows, model, degree_mode: str, embedding_cache):
    memory_rows = memory_rows[:32]
    base_ids = ["query-memory-root", *[row["node_id"] for row in memory_rows]]
    base_texts = [record.query, *[row["text"] for row in memory_rows]]
    base_embeddings = cached_encode(model, base_texts, embedding_cache)
    node_embeddings = dict(zip(base_ids, base_embeddings))
    metadata = {"query-memory-root": {"text": record.query, "node_kind": "query_root"}}
    edges = []
    for row in memory_rows:
        metadata[row["node_id"]] = {"text": row["text"], "title": row["page_id"], "node_kind": "sentence"}
        edges.append(
            ProtocolEdge(
                source="query-memory-root", target=row["node_id"], relation="contains",
                origin="dataset_metadata", provenance_id=f"snapshot:{row['node_id']}",
                direction="both", verified=True, layer=EdgeLayer.SUPPORT, family="containment",
            )
        )
    index = TypedDualIndex(node_embeddings, edges, metadata)
    statuses = Counter()
    inserted_ids = []
    if acquired_rows:
        acquired_embeddings = cached_encode(model, [row["text"] for row in acquired_rows], embedding_cache)
    else:
        acquired_embeddings = np.empty((0, base_embeddings.shape[1]), dtype=np.float32)
    timestamp = datetime(2026, 8, 22, tzinfo=timezone.utc).isoformat()
    for row, embedding in zip(acquired_rows, acquired_embeddings):
        evidence = AcquiredEvidence(
            node_id=row["node_id"], text=row["text"], embedding=embedding,
            provenance_id=f"dataset-evidence:{row['node_id']}", source_time=timestamp,
            insertion_time=timestamp,
        )
        connection = ProtocolEdge(
            source="query-memory-root", target=row["node_id"], relation="contains",
            origin="dataset_metadata", provenance_id=f"acquisition:{row['node_id']}",
            direction="both", verified=True, layer=EdgeLayer.SUPPORT, family="containment",
        )
        index, result = index.insert_evidence(
            evidence, [connection], record.reference_policy, degree_mode=degree_mode,
            degree_cap=8, max_connections=4,
        )
        statuses[result.status] += 1
        if result.status == "inserted":
            inserted_ids.append(result.node_id)
    return statuses, inserted_ids


def evaluate_dataset(dataset: str, args, model):
    scores, threshold = protocol_inputs(dataset)
    bundle = load_extension_bundle(dataset, seed=args.seed, memory_fraction=args.memory_fraction)
    validation_ids = set(bundle.metadata["split_record_ids"]["validation"])
    if validation_ids != set(scores):
        missing = sorted(validation_ids - set(scores))
        extra = sorted(set(scores) - validation_ids)
        raise ValueError(f"V2 split mismatch for {dataset}: missing={missing[:3]} extra={extra[:3]}")
    resources = fever_resources(bundle) if dataset == "fever" else bundle
    records = {record.record_id: record for record in bundle.records}
    rows = []
    print(f"[{dataset}] validation={len(validation_ids)} threshold={threshold:.6f}", flush=True)
    for position, query_id in enumerate(sorted(validation_ids), 1):
        record = records[query_id]
        score = float(scores[query_id]["score"])
        triggered = score >= threshold
        if triggered:
            memory, external = candidate_pools(dataset, record, resources, args.sentence_pool)
            semantic = top_sentences(external, "lexical_score", args.budget)
            bm25 = bm25_sentence_rerank(external, record.query, args.budget)
            garden = graph_bridge_rerank(record.query, external, memory, args.budget)
            unified = unified_acquisition_rerank(record.query, external, memory, args.budget)
        else:
            memory, semantic, bm25, garden, unified = [], [], [], [], []
        gold = set(record.gold_evidence_ids)
        method_rows = {
            "semantic": semantic,
            "bm25": bm25,
            "graphbridge-ablation": garden,
            "v2-garden-unified": unified,
        }
        embedding_cache = {}
        for method, acquired in method_rows.items():
            if triggered:
                statuses, inserted = update_with_rows(
                    record, memory, acquired, model, args.degree_mode, embedding_cache
                )
            else:
                statuses, inserted = Counter(), []
            retrieved_ids = {row["node_id"] for row in acquired}
            rows.append(
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "dataset": dataset,
                    "split": "validation",
                    "query_id": query_id,
                    "label": int(scores[query_id]["label"]),
                    "v2_score": score,
                    "train_id_threshold": threshold,
                    "triggered": int(triggered),
                    "method": method,
                    "budget": args.budget,
                    "gold_evidence_count": len(gold),
                    "retrieved_gold_count": len(gold & retrieved_ids),
                    "evidence_hit": int(bool(gold & retrieved_ids)),
                    "evidence_set_covered": int(bool(gold) and gold <= retrieved_ids),
                    "verified_inserted": len(inserted),
                    "inserted_unconnected": statuses["inserted_unconnected"],
                    "duplicate": statuses["duplicate"],
                    "conflict": statuses["conflict"],
                    "degree_mode": args.degree_mode,
                }
            )
        if position % 100 == 0 or position == len(validation_ids):
            print(f"  [{dataset}] {position}/{len(validation_ids)}", flush=True)
    return rows


def summary_rows(detail_rows):
    groups = {}
    for row in detail_rows:
        key = (row["dataset"], row["method"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for (dataset, method), rows in sorted(groups.items()):
        triggered = [row for row in rows if row["triggered"]]
        ood_triggered = [row for row in triggered if row["label"] == 1]
        summaries.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "dataset": dataset,
                "split": "validation",
                "method": method,
                "queries": len(rows),
                "triggered": len(triggered),
                "ood_triggered": len(ood_triggered),
                "trigger_rate": np.mean([row["triggered"] for row in rows]),
                "ood_evidence_hit": np.mean([row["evidence_hit"] for row in ood_triggered]) if ood_triggered else 0.0,
                "ood_evidence_set_coverage": np.mean([row["evidence_set_covered"] for row in ood_triggered]) if ood_triggered else 0.0,
                "mean_verified_inserted": np.mean([row["verified_inserted"] for row in triggered]) if triggered else 0.0,
                "unconnected_insertions": sum(row["inserted_unconnected"] for row in triggered),
                "conflicts": sum(row["conflict"] for row in triggered),
            }
        )
    return summaries


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty result: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.datasets != "fever,scifact":
        raise ValueError("V2 acquisition main set is fixed to fever,scifact in the approved protocol")
    print(f"protocol={PROTOCOL_VERSION} datasets={args.datasets} split=validation model={args.model}", flush=True)
    model = SentenceTransformer(args.model, device=args.device, local_files_only=True)
    detail = []
    for dataset in args.datasets.split(","):
        detail.extend(evaluate_dataset(dataset, args, model))
    summaries = summary_rows(detail)
    stem = f"garden_v2_acquisition_update_{args.output_tag}_{args.degree_mode}_seed{args.seed}"
    write_csv(OUT_DIR / f"{stem}_details.csv", detail)
    write_csv(OUT_DIR / f"{stem}.csv", summaries)
    (OUT_DIR / f"{stem}.json").write_text(
        json.dumps({"protocol_version": PROTOCOL_VERSION, "config": vars(args), "summary": summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {stem}.csv details={len(detail)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="fever,scifact")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--sentence-pool", type=int, default=64)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--degree-mode", choices=("none", "total", "capped_typed"), default="capped_typed")
    parser.add_argument("--output-tag", default="unified-v2")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
    normalized_row_values,
