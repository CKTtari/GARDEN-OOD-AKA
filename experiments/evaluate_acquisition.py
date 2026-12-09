"""RQ6: fixed-trigger acquisition with typed insertion and post-update closure.

This runner evaluates acquisition baselines at budgets 1, 3, and 5 on the FEVER
and MultiFC evidence pools, then applies typed insertion before measuring
post-update evidence retrieval.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from garden_architectures import TypedDualIndex
from garden_dataset_adapters import load_extension_bundle
from acquisition_updates import unified_acquisition_rerank, update_with_rows
from acquisition_baselines import metric_rows, normalize_multifc, read_rows
from additional_acquisition_baselines import greedy_mmr_select, random_select
from fever_external_acquisition_run import (
    bm25_sentence_rerank,
    boundary_only_rerank,
    graph_bridge_rerank,
    load_page_store,
    sentence_pool,
    top_sentences,
)
from multifc_acquisition import batch_typed_update, read_candidates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PROTOCOL = "garden-rq6-closure-train-only"
BUDGETS = (1, 3, 5)


def ensure_embeddings(model, texts, cache):
    missing = list(dict.fromkeys(text for text in texts if text not in cache))
    if missing:
        values = model.encode(
            missing,
            batch_size=128,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cache.update(zip(missing, np.asarray(values, dtype=np.float32)))


def ensure_node_ids(dataset, rows):
    if dataset == "fever":
        for row in rows:
            row.setdefault("node_id", f"fever-sentence::{row['page_id']}::{row['sentence_id']}")
    return rows


def update_real(dataset, record, memory, acquired, model, cache):
    if dataset == "fever":
        return update_with_rows(record, memory, acquired, model, "capped_typed", cache)
    ensure_embeddings(model, [record.query] + [row["text"] for row in memory + acquired], cache)
    return batch_typed_update(record, memory, acquired, cache, "capped_typed")


def post_update_coverage(record, memory, inserted_rows):
    """Measure node-level evidence closure in the updated typed index."""
    available = {
        row.get("node_id", f"fever-sentence::{row['page_id']}::{row['sentence_id']}")
        for row in memory + inserted_rows
    }
    gold = set(record.gold_evidence_ids)
    return int(bool(gold & available)), int(bool(gold) and gold <= available)


def evidence_metrics(record, rows):
    gold = set(record.gold_evidence_ids)
    got = {
        row.get("node_id", f"fever-sentence::{row['page_id']}::{row['sentence_id']}")
        for row in rows
    }
    return int(bool(gold & got)), int(bool(gold) and gold <= got)


def method_pools(dataset, record, memory, external, budget, seed):
    bm25 = bm25_sentence_rerank(external, record.query, len(external))
    semantic = top_sentences(external, "semantic_cosine", budget)
    methods = {
        "BM25-Sentence": bm25[:budget],
        "Semantic": semantic,
        "Random": random_select(external, budget, seed, record.record_id),
        "Greedy-MMR": greedy_mmr_select(external, budget),
    }
    if dataset == "fever":
        methods["Boundary-only"] = boundary_only_rerank(external, memory, budget)
        methods["GARDEN-GraphBridge"] = graph_bridge_rerank(record.query, external, memory, budget)
    else:
        methods["GARDEN-GraphBridge"] = unified_acquisition_rerank(record.query, external, memory, budget)
    return methods


def process_query(dataset, record, memory, external, model, seed, triggered, selected_methods=None, embedding_cache=None):
    rows = []
    if not triggered:
        return rows
    ensure_node_ids(dataset, memory)
    ensure_node_ids(dataset, external)
    cache = {} if embedding_cache is None else embedding_cache
    ensure_embeddings(model, [record.query] + [row['text'] for row in external], cache)
    for row in external:
        row['semantic_cosine'] = float(np.dot(cache[record.query], cache[row['text']]))
    for budget in BUDGETS:
        selected_by_method = method_pools(dataset, record, memory, list(external), budget, seed)
        for method, selected in selected_by_method.items():
            if selected_methods is not None and method not in selected_methods:
                continue
            statuses, inserted_ids = update_real(dataset, record, memory, selected, model, cache)
            inserted_set = set(inserted_ids)
            inserted_rows = [
                row for row in selected
                if row.get("node_id", f"fever-sentence::{row['page_id']}::{row['sentence_id']}") in inserted_set
            ]
            pre_hit, pre_coverage = evidence_metrics(record, selected)
            post_hit, post_coverage = post_update_coverage(record, memory, inserted_rows)
            label = {"id": 0, "coverage_ood": 1, "structural_ood": 2}.get(record.label.value, 3)
            rows.append({
                "protocol_version": PROTOCOL,
                "dataset": dataset,
                "split": "validation",
                "query_id": record.record_id,
                "method": method,
                "budget": budget,
                "label": label,
                "triggered": 1,
                "ood_triggered": int(label != 0),
                "pre_evidence_hit": pre_hit,
                "pre_set_coverage": pre_coverage,
            "post_update_evidence_hit": post_hit,
            "post_update_set_coverage": post_coverage,
                "inserted": len(inserted_rows),
                "duplicate": int(statuses.get("duplicate", 0)),
                "conflict": int(statuses.get("conflict", 0)),
                "inserted_unconnected": int(statuses.get("inserted_unconnected", 0)),
            })
    return rows


def run_dataset(dataset, scores, thresholds, model, seed, limit, selected_methods=None, checkpoint=None, resume=False):
    print(f"{dataset}: loading the original dataset adapter", flush=True)
    bundle = load_extension_bundle(dataset, seed=seed, memory_fraction=0.65)
    print(f"{dataset}: adapter ready, records={len(bundle.records)}", flush=True)
    records = {record.record_id: record for record in bundle.records}
    validation_ids = bundle.metadata["split_record_ids"]["validation"]
    if limit:
        validation_ids = validation_ids[:limit]
    if dataset == "fever":
        import fever_external_acquisition_run as fever
        candidates = {str(row["id"]): row for row in fever.read_jsonl(ROOT / bundle.metadata["candidate_cache"])}
        pages = load_page_store(ROOT / bundle.metadata["page_store"])
    else:
        memory_ids = set(bundle.metadata["memory_node_ids"])
    output = []
    completed = set()
    if checkpoint is not None and checkpoint.exists():
        if not resume:
            raise FileExistsError(f'Existing checkpoint requires --resume: {checkpoint}')
        output = read_rows(checkpoint)
        numeric_fields = ('budget', 'label', 'triggered', 'ood_triggered', 'pre_evidence_hit',
                          'pre_set_coverage', 'post_update_evidence_hit', 'post_update_set_coverage',
                          'inserted', 'duplicate', 'conflict', 'inserted_unconnected')
        for row in output:
            for field in numeric_fields:
                row[field] = int(row[field])
        expected_methods = selected_methods or {'BM25-Sentence', 'Semantic', 'Random', 'Greedy-MMR', 'GARDEN-GraphBridge'} | ({'Boundary-only'} if dataset == 'fever' else set())
        by_query = defaultdict(list)
        for row in output:
            if row['dataset'] != dataset:
                raise ValueError('Checkpoint dataset mismatch')
            by_query[row['query_id']].append(row)
        expected_keys = {(method, budget) for method in expected_methods for budget in BUDGETS}
        for query_id, saved in by_query.items():
            if len(saved) != len(expected_keys) or {(r['method'], int(r['budget'])) for r in saved} != expected_keys:
                raise ValueError(f'Incomplete query checkpoint: {query_id}; inspect before resuming')
            completed.add(query_id)
        print(f'{dataset}: resuming {len(completed)} saved triggered queries', flush=True)
    triggered_count = 0
    embedding_cache = {}
    for position, query_id in enumerate(validation_ids, 1):
        record = records[query_id]
        score = scores.get((dataset, query_id))
        if score is None:
            raise ValueError(f"Missing {dataset} detector score for {query_id}")
        triggered = float(score["score"]) >= thresholds[dataset]
        if triggered:
            triggered_count += 1
            if dataset == "fever":
                source = candidates.get(str(query_id))
                if source is None:
                    raise ValueError(f"Missing FEVER candidate row for {query_id}")
                memory = sentence_pool(source["claim"], source["memory_pages"], pages, 40)
                external = sentence_pool(source["claim"], source["external_pages"], pages, 40)
            else:
                memory, external = read_candidates(query_id, memory_ids)
                normalize_multifc(memory)
                normalize_multifc(external)
            if query_id not in completed:
                # Repeated corpus sentences have the same encoder representation.
                # Bound this regenerable cache to keep the CPU run within memory limits.
                if len(embedding_cache) > 50000:
                    embedding_cache.clear()
                new_rows = process_query(dataset, record, memory, external, model, seed, True, selected_methods, embedding_cache)
                if checkpoint is not None:
                    needs_header = not checkpoint.exists()
                    with checkpoint.open('a', encoding='utf-8', newline='') as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(new_rows[0]))
                        if needs_header:
                            writer.writeheader()
                        writer.writerows(new_rows)
                        handle.flush()
                output.extend(new_rows)
        if position % 100 == 0 or position == len(validation_ids):
            print(f"{dataset}: {position}/{len(validation_ids)} queries, triggered={triggered_count}", flush=True)
    print(f"{dataset}: completed queries={len(validation_ids)} triggered={triggered_count}", flush=True)
    return output


def summarize(details):
    grouped = defaultdict(list)
    for row in details:
        if int(row["ood_triggered"]):
            grouped[(row["dataset"], row["method"], int(row["budget"]))].append(row)
    summary = []
    for (dataset, method, budget), rows in sorted(grouped.items()):
        n = len(rows)
        summary.append({
            "protocol_version": PROTOCOL,
            "dataset": dataset,
            "method": method,
            "budget": budget,
            "ood_queries": n,
            "pre_evidence_hit": sum(r["pre_evidence_hit"] for r in rows) / n,
            "pre_set_coverage": sum(r["pre_set_coverage"] for r in rows) / n,
            "post_update_evidence_hit": sum(r["post_update_evidence_hit"] for r in rows) / n,
            "post_update_set_coverage": sum(r["post_update_set_coverage"] for r in rows) / n,
            "mean_inserted": sum(r["inserted"] for r in rows) / n,
            "conflict_rate": sum(int(r["conflict"] > 0) for r in rows) / n,
            "unconnected_rate": sum(int(r["inserted_unconnected"] > 0) for r in rows) / n,
        })
    return summary


def write_outputs(details, args):
    summary = summarize(details)
    stem = OUT / f"rq6_garden_closure_seed{args.seed}_{args.output_tag}"
    with stem.with_name(stem.name + "_details.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    with stem.with_suffix(".csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    stem.with_suffix(".json").write_text(json.dumps({
        "protocol": PROTOCOL,
        "seed": args.seed,
        "budgets": list(BUDGETS),
        "datasets": args.datasets.split(','),
        "methods": sorted({row['method'] for row in details}),
        "semantic_selector": "cosine similarity of normalized query/passage embeddings",
        "model": args.model,
        "device": args.device,
        "embedding_normalization": True,
        "limit": args.limit,
        "scores": args.scores,
        "operating": args.operating,
        "synthetic_data": False,
    }, indent=2), encoding="utf8")
    print(f"wrote {stem}.csv rows={len(summary)} details={len(details)}", flush=True)


def main(args):
    scores = {(row["dataset"], row["query_id"]): row for row in read_rows(Path(args.scores))}
    thresholds = {row["dataset"]: float(row["threshold"]) for row in read_rows(Path(args.operating))}
    print(f"loading encoder {args.model} on {args.device}", flush=True)
    model = SentenceTransformer(args.model, device=args.device, local_files_only=True)
    print(f"encoder ready on {model.device}", flush=True)
    details = []
    selected_methods = set(args.methods.split(',')) if args.methods else None
    for dataset in args.datasets.split(','):
        if dataset not in {'fever', 'multifc'}:
            raise ValueError(f'Unsupported acquisition dataset: {dataset}')
        checkpoint = OUT / f'rq6_garden_closure_seed{args.seed}_{args.output_tag}_{dataset}_checkpoint.csv'
        details.extend(run_dataset(dataset, scores, thresholds, model, args.seed, args.limit, selected_methods, checkpoint, args.resume))
    if not details:
        raise RuntimeError("No triggered queries produced closure rows")
    write_outputs(details, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--operating", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--datasets", default="fever,multifc")
    parser.add_argument("--methods", default="", help="Comma-separated methods; empty runs all")
    parser.add_argument("--output-tag", default="semantic-corrected")
    parser.add_argument("--resume", action='store_true', help='Resume complete queries from the per-query CSV checkpoint')
    main(parser.parse_args())
