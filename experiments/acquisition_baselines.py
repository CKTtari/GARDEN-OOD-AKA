"""RQ6 acquisition comparison on the FEVER and MultiFC evidence pools."""
from __future__ import annotations

import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path

from garden_dataset_adapters import load_extension_bundle
from fever_external_acquisition_run import (
    add_graph_bridge_scores, bm25_sentence_rerank, load_page_store,
    normalized_row_values, sentence_pool, top_sentences,
)
from acquisition_updates import unified_acquisition_rerank
from multifc_acquisition import read_candidates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read_rows(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_rows(dataset, method, query_id, record, selected):
    gold = set(record.gold_evidence_ids)
    got = {
        row.get("node_id", f"fever-sentence::{row['page_id']}::{row['sentence_id']}")
        for row in selected
    }
    return {
        "protocol_version": "garden-acquisition-train-only",
        "dataset": dataset, "split": "validation", "query_id": query_id,
        "method": method, "label": {"id": 0, "coverage_ood": 1, "structural_ood": 2}.get(record.label.value, 3),
        "triggered": 1, "budget": len(selected),
        "gold_evidence_count": len(gold),
        "retrieved_gold_count": len(gold & got),
        "evidence_hit": int(bool(gold & got)),
        "evidence_set_covered": int(bool(gold) and gold <= got),
    }


def normalize_multifc(rows):
    for rank, row in enumerate(rows, 1):
        row["sentence_id"] = int(row.get("rank", rank) or rank)
        row["trace_score"] = 1.0 / max(row["sentence_id"], 1)
        row["page_score"] = 1.0
        row["lexical_score"] = 0.0
        row["title_cover"] = 0.0
        row["rank_prior"] = row["trace_score"]
    return rows


def run_fever(scores, thresholds, budget, seed):
    import fever_external_acquisition_run as fever
    print("fever: loading dataset bundle", flush=True)
    bundle = load_extension_bundle("fever", seed=seed, memory_fraction=0.65)
    candidate_path = ROOT / bundle.metadata["candidate_cache"]
    page_path = ROOT / bundle.metadata["page_store"]
    candidates = {str(row["id"]): row for row in fever.read_jsonl(candidate_path)}
    pages = load_page_store(page_path)
    print(f"fever: loaded {len(bundle.records)} records, {len(candidates)} candidates, {len(pages)} pages", flush=True)
    records = {record.record_id: record for record in bundle.records}
    rows = []
    validation_ids = bundle.metadata["split_record_ids"]["validation"]
    for position, query_id in enumerate(validation_ids, 1):
        record = records[query_id]
        score = scores.get(("fever", query_id))
        if score is None:
            raise ValueError(f"Missing FEVER score: {query_id}")
        if float(score["score"]) < thresholds["fever"]:
            continue
        source = candidates.get(str(query_id))
        if source is None:
            raise ValueError(f"Missing FEVER candidate row: {query_id}")
        memory_pool = sentence_pool(source["claim"], source["memory_pages"], pages, 40)
        external_pool = sentence_pool(source["claim"], source["external_pages"], pages, 40)
        methods = {
            "BM25-Sentence": bm25_sentence_rerank(external_pool, record.query, budget),
            "Semantic": top_sentences(external_pool, "lexical_score", budget),
            "Boundary-only": fever.boundary_only_rerank(external_pool, memory_pool, budget),
            "GARDEN-GraphBridge": fever.graph_bridge_rerank(record.query, external_pool, memory_pool, budget),
        }
        for method, selected in methods.items():
            rows.append(metric_rows("fever", method, query_id, record, selected))
        if position % 500 == 0 or position == len(validation_ids):
            print(f"fever: triggered acquisition {position}/{len(validation_ids)}", flush=True)
    print(f"fever: completed {len(rows)} method rows", flush=True)
    return rows


def run_multifc(scores, thresholds, budget, seed):
    print("multifc: loading dataset bundle", flush=True)
    bundle = load_extension_bundle("multifc", seed=seed, memory_fraction=0.65)
    records = {record.record_id: record for record in bundle.records}
    memory_ids = set(bundle.metadata["memory_node_ids"])
    rows = []
    validation_ids = bundle.metadata["split_record_ids"]["validation"]
    print(f"multifc: loaded {len(bundle.nodes)} nodes and {len(validation_ids)} validation queries", flush=True)
    for position, query_id in enumerate(validation_ids, 1):
        record = records[query_id]
        score = scores.get(("multifc", query_id))
        if score is None:
            raise ValueError(f"Missing MultiFC score: {query_id}")
        if float(score["score"]) < thresholds["multifc"]:
            continue
        memory, external = read_candidates(query_id, memory_ids)
        normalize_multifc(memory); normalize_multifc(external)
        bm25 = bm25_sentence_rerank(external, record.query, len(external))
        semantic = top_sentences(external, "lexical_score", budget)
        garden = unified_acquisition_rerank(record.query, external, memory, budget)
        methods = {"BM25-Sentence": bm25[:budget], "Semantic": semantic, "GARDEN-GraphBridge": garden}
        for method, selected in methods.items():
            rows.append(metric_rows("multifc", method, query_id, record, selected))
        if position % 500 == 0 or position == len(validation_ids):
            print(f"multifc: triggered acquisition {position}/{len(validation_ids)}", flush=True)
    print(f"multifc: completed {len(rows)} method rows", flush=True)
    return rows


def main(args):
    score_rows = {(row["dataset"], row["query_id"]): row for row in read_rows(Path(args.scores))}
    thresholds = {row["dataset"]: float(row["threshold"]) for row in read_rows(Path(args.operating))}
    required = {"fever", "multifc"}
    if not required <= set(thresholds):
        raise ValueError(f"Missing thresholds: {sorted(required - thresholds)}")
    details = run_fever(score_rows, thresholds, args.budget, args.seed)
    details.extend(run_multifc(score_rows, thresholds, args.budget, args.seed))
    summary = []
    grouped = defaultdict(list)
    for row in details:
        grouped[(row["dataset"], row["method"])].append(row)
    total_queries = {"fever": 3333, "multifc": 3461}
    for (dataset, method), rows in sorted(grouped.items()):
        ood_rows = [row for row in rows if int(row["label"]) != 0]
        if not ood_rows:
            raise ValueError(f"No OOD-triggered rows for {dataset}/{method}")
        summary.append({
            "protocol_version": "garden-acquisition-train-only",
            "dataset": dataset, "method": method, "triggered_queries": len(rows),
            "ood_triggered_queries": len(ood_rows),
            "total_queries": total_queries[dataset],
            "trigger_rate": len(rows) / total_queries[dataset],
            "ood_evidence_hit": sum(r["evidence_hit"] for r in ood_rows) / len(ood_rows),
            "ood_evidence_set_coverage": sum(r["evidence_set_covered"] for r in ood_rows) / len(ood_rows),
        })
    stem = OUT / f"rq6_garden_acquisition_baselines_seed{args.seed}"
    with stem.with_name(stem.name + "_details.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0])); writer.writeheader(); writer.writerows(details)
    with stem.with_suffix(".csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    stem.with_suffix(".json").write_text(json.dumps({"config": vars(args), "protocol": "real evidence pools; no synthetic data"}, indent=2), encoding="utf8")
    print(f"wrote {stem}.csv rows={len(summary)} details={len(details)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True); parser.add_argument("--operating", required=True)
    parser.add_argument("--seed", type=int, default=13); parser.add_argument("--budget", type=int, default=5)
    main(parser.parse_args())
