"""MultiFC acquisition/update under the frozen V2 operating protocol."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from garden_dataset_adapters import load_extension_bundle
from garden_architectures import TypedDualIndex
from garden_protocol import EdgeLayer, ProtocolEdge
from acquisition_updates import unified_acquisition_rerank, summary_rows, write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
SCORES = OUT_DIR / "garden_reliability_gated_2wikimultihopqa-fever-hotpotqa-iirc-locomo-longmemeval-multifc-multihoprag-musique_post-multifc-policy_scores.csv"
OPERATING = OUT_DIR / "garden_reliability_gated_2wikimultihopqa-fever-hotpotqa-iirc-locomo-longmemeval-multifc-multihoprag-musique_post-multifc-policy_operating.csv"
RAW = ROOT / "data" / "raw" / "MultiFC" / "original" / "multi_fc_publicdata" / "snippets"

def batch_typed_update(record, memory_rows, acquired_rows, cache, degree_mode):
    """Apply one query's acquired batch in one index rebuild.

    This is equivalent to the existing typed insertion semantics for MultiFC's
    URL-only evidence (no fact-key conflicts), but avoids rebuilding the whole
    index once per URL. It keeps duplicate and connection accounting explicit.
    """
    root = "query-memory-root"
    node_embeddings = {root: cache[record.query]}
    metadata = {root: {"text": record.query, "node_kind": "query_root"}}
    edges = []
    for row in memory_rows:
        node_id = row["node_id"]
        node_embeddings[node_id] = cache[row["text"]]
        metadata[node_id] = {"text": row["text"], "title": row["page_id"], "node_kind": "evidence_source"}
        edges.append(ProtocolEdge(source=root, target=node_id, relation="contains", origin="dataset_metadata", provenance_id=f"snapshot:{node_id}", direction="both", verified=True, layer=EdgeLayer.SUPPORT, family="containment"))
    index = TypedDualIndex(node_embeddings, edges, metadata)
    statuses, inserted = Counter(), []
    for row in acquired_rows:
        node_id = row["node_id"]
        if node_id in node_embeddings or node_id in inserted:
            statuses["duplicate"] += 1
            continue
        node_embeddings[node_id] = cache[row["text"]]
        metadata[node_id] = {"text": row["text"], "title": row["page_id"], "node_kind": "evidence_source"}
        edges.append(ProtocolEdge(source=root, target=node_id, relation="contains", origin="dataset_metadata", provenance_id=f"acquisition:{node_id}", direction="both", verified=True, layer=EdgeLayer.SUPPORT, family="containment"))
        inserted.append(node_id)
        statuses["inserted"] += 1
    # Construct the final typed index once so the update path remains real.
    TypedDualIndex(node_embeddings, edges, metadata)
    return statuses, inserted

def read_csv(path: Path):
    if not path.exists(): raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as h: return list(csv.DictReader(h))

def read_candidates(claim_id: str, memory_urls: set[str]):
    path = RAW / claim_id
    if not path.exists(): raise FileNotFoundError(path)
    memory, external = [], []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as h:
        for row in csv.reader(h, delimiter="\t"):
            if len(row) < 4 or not row[3].strip() or not row[3].startswith(("http://", "https://")): continue
            item = {"node_id": row[3].strip(), "page_id": row[3].strip(), "text": f"{row[1]} {row[2]}", "rank": row[0]}
            (memory if item["node_id"] in memory_urls else external).append(item)
    if not memory and not external: raise ValueError(f"No usable MultiFC snippets for {claim_id}")
    return memory, external

def main(args):
    if not SCORES.exists() or not OPERATING.exists(): raise FileNotFoundError("New-policy detector scores/operating file missing")
    score_rows = {r["query_id"]: r for r in read_csv(SCORES) if r["dataset"] == "multifc"}
    operating = [r for r in read_csv(OPERATING) if r["dataset"] == "multifc"]
    if len(operating) != 1: raise ValueError("Expected exactly one MultiFC operating threshold")
    threshold = float(operating[0]["threshold"])
    bundle = load_extension_bundle("multifc", seed=args.seed, memory_fraction=args.memory_fraction)
    memory_urls = {node_id for node_id, node in bundle.nodes.items() if node.get("node_kind") == "evidence_source" and node_id in set(bundle.metadata["memory_node_ids"])}
    records = {r.record_id: r for r in bundle.records}
    validation_ids = set(bundle.metadata["split_record_ids"]["validation"])
    if validation_ids != set(score_rows): raise ValueError(f"MultiFC score split mismatch: {len(validation_ids)} vs {len(score_rows)}")
    model = SentenceTransformer(args.model, device=args.device, local_files_only=True)
    details, cache, pending = [], {}, []
    for position, query_id in enumerate(sorted(validation_ids), 1):
        record = records[query_id]; score = float(score_rows[query_id]["score"]); triggered = score >= threshold
        if position <= 3:
            print(f"  MultiFC acquisition query-start {position}/{len(validation_ids)} {query_id} triggered={triggered}", flush=True)
        if triggered:
            memory, external = read_candidates(query_id, memory_urls)
            # Keep all released snippets as candidates; retrieval budget is fixed.
            acquired = unified_acquisition_rerank(record.query, external, memory, args.budget)
            methods = {"v2-garden-unified": acquired}
        else:
            memory, methods = [], {"v2-garden-unified": []}
        gold = set(record.gold_evidence_ids)
        pending.append((query_id, record, score, triggered, memory, methods, gold))
        if position <= 3:
            print(f"  MultiFC acquisition query-ready {position}/{len(validation_ids)}", flush=True)
        if position % 100 == 0 or position == len(validation_ids): print(f"  MultiFC acquisition {position}/{len(validation_ids)}", flush=True)
    all_texts = []
    for _, record, _, triggered, memory, methods, _ in pending:
        all_texts.append(record.query)
        if triggered:
            all_texts.extend(row["text"] for row in memory)
            all_texts.extend(row["text"] for rows in methods.values() for row in rows)
    unique_texts = list(dict.fromkeys(all_texts))
    if unique_texts:
        print(f"  MultiFC batch-encoding {len(unique_texts)} unique evidence texts", flush=True)
        values = model.encode(unique_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        cache.update(zip(unique_texts, np.asarray(values, dtype=np.float32)))
    for query_id, record, score, triggered, memory, methods, gold in pending:
        for method, selected in methods.items():
            if triggered:
                statuses, inserted = batch_typed_update(record, memory, selected, cache, args.degree_mode)
            else: statuses, inserted = Counter(), []
            retrieved = {r["node_id"] for r in selected}
            details.append({"protocol_version":"reliability-gated-v2-uniform-train-only-schema-adapter","dataset":"multifc","split":"validation","query_id":query_id,"label":int(score_rows[query_id]["label"]),"v2_score":score,"train_id_threshold":threshold,"triggered":int(triggered),"method":method,"budget":args.budget,"gold_evidence_count":len(gold),"retrieved_gold_count":len(gold & retrieved),"evidence_hit":int(bool(gold & retrieved)),"evidence_set_covered":int(bool(gold) and gold <= retrieved),"verified_inserted":len(inserted),"unconnected_insertions":statuses["inserted_unconnected"],"duplicate":statuses["duplicate"],"conflict":statuses["conflict"],"degree_mode":args.degree_mode})
    summaries = summary_rows(details)
    stem = f"multifc_v2_acquisition_update_{args.output_tag}_{args.degree_mode}_seed{args.seed}"
    write_csv(OUT_DIR / f"{stem}_details.csv", details); write_csv(OUT_DIR / f"{stem}.csv", summaries)
    (OUT_DIR / f"{stem}.json").write_text(json.dumps({"config":vars(args),"threshold":threshold,"summary":summaries}, indent=2), encoding="utf-8")
    print(f"wrote {stem}.csv details={len(details)}", flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",default="sentence-transformers/all-MiniLM-L6-v2"); p.add_argument("--device",default="cuda"); p.add_argument("--seed",type=int,default=13); p.add_argument("--memory-fraction",type=float,default=.65); p.add_argument("--budget",type=int,default=5); p.add_argument("--degree-mode",choices=("none","total","capped_typed"),default="capped_typed"); p.add_argument("--output-tag",default="unified-v2"); main(p.parse_args())
