"""RQ6 acquisition controls: Random, retrieval-disagreement Uncertainty, and Greedy-MMR.

The runner reuses the detector trigger, evidence pools, and budget. All
selectors use released evidence only; gold evidence is consumed only by
metric_rows for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from garden_dataset_adapters import load_extension_bundle
from fever_external_acquisition_run import bm25_sentence_rerank, load_page_store, sentence_pool
from acquisition_baselines import metric_rows, normalize_multifc, read_rows
from multifc_acquisition import read_candidates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PROTOCOL = "garden-acquisition-extended-train-only"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def row_key(row):
    return str(row.get("page_id", "")), int(row.get("sentence_id", 0))


def minmax(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    return np.zeros_like(arr) if hi - lo < 1e-12 else (arr - lo) / (hi - lo)


def random_select(pool, budget, seed, query_id):
    rng = random.Random(f"{seed}:{query_id}")
    rows = list(pool)
    rng.shuffle(rows)
    chosen, seen = [], set()
    for row in rows:
        if row_key(row) in seen:
            continue
        chosen.append(row)
        seen.add(row_key(row))
        if len(chosen) >= budget:
            break
    return chosen


def uncertainty_select(pool, budget):
    """Select candidates with disagreement among independent retrieval signals."""
    fields = ("bm25_score", "lexical_score", "trace_score", "page_score")
    normalized = {field: minmax([float(row.get(field, 0.0) or 0.0) for row in pool]) for field in fields}
    disagreement = np.std(np.vstack([normalized[field] for field in fields]), axis=0)
    bm25 = normalized["bm25_score"]
    order = sorted(
        range(len(pool)),
        key=lambda i: (-float(disagreement[i]), -float(bm25[i]), row_key(pool[i])),
    )
    return [pool[i] for i in order[:budget]]


def token_set(row):
    return set(TOKEN_RE.findall(f"{row.get('page_id', '')} {row.get('text', '')}".lower()))


def jaccard(left, right):
    union = left | right
    return 0.0 if not union else len(left & right) / len(union)


def greedy_mmr_select(pool, budget, relevance_weight=0.70):
    """Greedy relevance-diversity selection over the released candidate pool."""
    if not pool:
        return []
    relevance = minmax([float(row.get("bm25_score", 0.0) or 0.0) for row in pool])
    tokens = [token_set(row) for row in pool]
    selected, remaining = [], set(range(len(pool)))
    while remaining and len(selected) < budget:
        best = max(
            remaining,
            key=lambda i: (
                relevance_weight * float(relevance[i])
                - (1.0 - relevance_weight) * max((jaccard(tokens[i], tokens[j]) for j in selected), default=0.0),
                -float(row_key(pool[i])[1]),
                row_key(pool[i]),
            ),
        )
        selected.append(best)
        remaining.remove(best)
    return [pool[i] for i in selected]


def selectors(pool, query, budget, seed, query_id):
    bm25_sentence_rerank(pool, query, len(pool))
    return {
        "Random": random_select(pool, budget, seed, query_id),
        "Uncertainty": uncertainty_select(pool, budget),
        "Greedy-MMR": greedy_mmr_select(pool, budget),
    }


def append_rows(output, dataset, record, query_id, selected_by_method):
    for method, selected in selected_by_method.items():
        row = metric_rows(dataset, method, query_id, record, selected)
        row["protocol_version"] = PROTOCOL
        output.append(row)


def run_fever(scores, thresholds, budget, seed):
    import fever_external_acquisition_run as fever

    print("fever: loading extended RQ6 bundle", flush=True)
    bundle = load_extension_bundle("fever", seed=seed, memory_fraction=0.65)
    candidates = {str(row["id"]): row for row in fever.read_jsonl(ROOT / bundle.metadata["candidate_cache"])}
    pages = load_page_store(ROOT / bundle.metadata["page_store"])
    records = {record.record_id: record for record in bundle.records}
    output, triggered = [], 0
    validation_ids = bundle.metadata["split_record_ids"]["validation"]
    for position, query_id in enumerate(validation_ids, 1):
        record = records[query_id]
        score = scores.get(("fever", query_id))
        if score is None:
            raise ValueError(f"Missing FEVER score: {query_id}")
        if float(score["score"]) < thresholds["fever"]:
            continue
        triggered += 1
        source = candidates.get(str(query_id))
        if source is None:
            raise ValueError(f"Missing FEVER candidate row: {query_id}")
        external_pool = sentence_pool(source["claim"], source["external_pages"], pages, 40)
        append_rows(output, "fever", record, query_id, selectors(external_pool, record.query, budget, seed, query_id))
        if position % 500 == 0 or position == len(validation_ids):
            print(f"fever: processed {position}/{len(validation_ids)} validation queries, triggered={triggered}", flush=True)
    print(f"fever: completed extended selectors, triggered={triggered}", flush=True)
    return output


def run_multifc(scores, thresholds, budget, seed):
    print("multifc: loading extended RQ6 bundle", flush=True)
    bundle = load_extension_bundle("multifc", seed=seed, memory_fraction=0.65)
    records = {record.record_id: record for record in bundle.records}
    memory_ids = set(bundle.metadata["memory_node_ids"])
    output, triggered = [], 0
    validation_ids = bundle.metadata["split_record_ids"]["validation"]
    for position, query_id in enumerate(validation_ids, 1):
        record = records[query_id]
        score = scores.get(("multifc", query_id))
        if score is None:
            raise ValueError(f"Missing MultiFC score: {query_id}")
        if float(score["score"]) < thresholds["multifc"]:
            continue
        triggered += 1
        _, external = read_candidates(query_id, memory_ids)
        normalize_multifc(external)
        append_rows(output, "multifc", record, query_id, selectors(external, record.query, budget, seed, query_id))
        if position % 500 == 0 or position == len(validation_ids):
            print(f"multifc: processed {position}/{len(validation_ids)} validation queries, triggered={triggered}", flush=True)
    print(f"multifc: completed extended selectors, triggered={triggered}", flush=True)
    return output


def write_outputs(details, args):
    grouped = defaultdict(list)
    for row in details:
        grouped[(str(row["dataset"]), str(row["method"]))].append(row)
    totals = {"fever": 3333, "multifc": 3461}
    summary = []
    for (dataset, method), rows in sorted(grouped.items()):
        ood = [row for row in rows if int(row["label"]) != 0]
        if not ood:
            raise ValueError(f"No OOD-triggered rows for {dataset}/{method}")
        summary.append({
            "protocol_version": PROTOCOL,
            "dataset": dataset,
            "method": method,
            "triggered_queries": len(rows),
            "ood_triggered_queries": len(ood),
            "total_queries": totals[dataset],
            "trigger_rate": len(rows) / totals[dataset],
            "ood_evidence_hit": sum(int(row["evidence_hit"]) for row in ood) / len(ood),
            "ood_evidence_set_coverage": sum(int(row["evidence_set_covered"]) for row in ood) / len(ood),
        })
    stem = OUT / f"rq6_garden_acquisition_extended_baselines_seed{args.seed}"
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
        "budget": args.budget,
        "selectors": {
            "Random": "seeded uniform sampling without replacement",
            "Uncertainty": "standard deviation of min-max normalized BM25, lexical, trace, and page signals",
            "Greedy-MMR": "greedy 0.70 relevance / 0.30 token-set diversity over BM25",
        },
        "scores": args.scores,
        "operating": args.operating,
        "synthetic_data": False,
    }, indent=2), encoding="utf8")
    print(f"wrote {stem}.csv rows={len(summary)} details={len(details)}", flush=True)


def main(args):
    score_rows = {(row["dataset"], row["query_id"]): row for row in read_rows(Path(args.scores))}
    thresholds = {row["dataset"]: float(row["threshold"]) for row in read_rows(Path(args.operating))}
    required = {"fever", "multifc"}
    if not required <= set(thresholds):
        raise ValueError(f"Missing thresholds: {sorted(required - set(thresholds))}")
    details = run_fever(score_rows, thresholds, args.budget, args.seed)
    details.extend(run_multifc(score_rows, thresholds, args.budget, args.seed))
    write_outputs(details, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--operating", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--budget", type=int, default=5)
    main(parser.parse_args())
