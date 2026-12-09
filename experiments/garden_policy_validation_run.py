"""Validation diagnostics for the frozen cross-dataset query-to-support policy."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from garden_dataset_adapters import LOADERS, DatasetBundle, load_extension_bundle
from garden_protocol import GraphView, edge_in_view
from garden_protocol_validation_run import encode, shared_policy_checkpoint, snapshot_node_ids
from garden_query_policy import build_policy_supervision_graph, derive_query_policy_supervision


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
CONTAINMENT_KINDS = {
    "article", "article_or_link_stub", "document", "page", "paragraph", "sentence", "session", "turn"
}


def available_families(bundle: DatasetBundle, record_index: int, cache: dict[object, set[str]]) -> set[str]:
    record = bundle.records[record_index]
    if bundle.name == "fever" or bundle.metadata.get("memory_node_ids"):
        key: object = ("global-memory",)
    elif bundle.name == "longmemeval":
        key = (record.record_id.rsplit("::", 1)[0], record.metadata["snapshot"])
    elif bundle.name == "locomo":
        key = (record.metadata["scene_id"], int(record.metadata["prefix_session"]))
    else:
        key = record.record_id
    if key in cache:
        return cache[key]
    included = snapshot_node_ids(bundle, record_index)
    families = {
        edge.resolved_family()
        for edge in bundle.edges
        if edge_in_view(edge, GraphView.ALL_EXTRACTED)
        and edge.source in included
        and edge.target in included
    }
    for node_id in included:
        metadata = bundle.nodes[node_id]
        if str(metadata.get("node_kind", "")).lower() in CONTAINMENT_KINDS:
            families.add("containment")
        if any(metadata.get(field) is not None for field in ("timestamp", "source_time", "session_position")):
            families.add("temporal")
    cache[key] = families
    return families


def policy_covers_path(predicted, target) -> bool:
    if not set(target.allowed_families).issubset(predicted.allowed_families):
        return False
    if predicted.direction != "both" and predicted.direction != target.direction:
        return False
    if "temporal" in target.allowed_families and predicted.temporal_constraint != target.temporal_constraint:
        return False
    return int(predicted.max_hops) >= int(target.max_hops)


def evaluate_dataset(bundle: DatasetBundle, model: SentenceTransformer, policy, args: argparse.Namespace) -> dict[str, object]:
    validation = sorted(bundle.metadata["split_indices"]["validation"], key=lambda index: bundle.records[index].record_id)
    embeddings = encode(model, [bundle.records[index].query for index in validation], args.batch_size)
    predictions = policy.predict(embeddings)
    supervision_graph = build_policy_supervision_graph(bundle.edges)
    tp = fp = fn = 0
    family_exact = direction_correct = temporal_correct = hops_correct = exact = 0
    jaccards: list[float] = []
    hop_errors: list[int] = []
    path_covered = gold_path_covered = gold_path_total = schema_masks = 0
    supervision_sources: Counter[str] = Counter()
    predicted_families: Counter[str] = Counter()
    family_cache: dict[object, set[str]] = {}
    for record_index, predicted in zip(validation, predictions):
        record = bundle.records[record_index]
        supervision = derive_query_policy_supervision(record, supervision_graph)
        target = supervision.policy
        supervision_sources[supervision.source] += 1
        expected = set(target.allowed_families)
        actual = set(predicted.allowed_families)
        tp += len(expected & actual)
        fp += len(actual - expected)
        fn += len(expected - actual)
        family_exact += int(expected == actual)
        direction_correct += int(predicted.direction == target.direction)
        temporal_correct += int(predicted.temporal_constraint == target.temporal_constraint)
        hops_correct += int(int(predicted.max_hops) == int(target.max_hops))
        hop_errors.append(abs(int(predicted.max_hops) - int(target.max_hops)))
        union = expected | actual
        jaccards.append(len(expected & actual) / len(union))
        covered = policy_covers_path(predicted, target)
        path_covered += int(covered)
        if supervision.source == "gold_shortest_paths":
            gold_path_total += 1
            gold_path_covered += int(covered)
        exact += int(
            expected == actual
            and predicted.direction == target.direction
            and predicted.temporal_constraint == target.temporal_constraint
            and int(predicted.max_hops) == int(target.max_hops)
        )
        predicted_families.update(actual)
        schema_masks += int(not (actual & available_families(bundle, record_index, family_cache)))
    n = len(validation)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "dataset": bundle.name,
        "split": "validation",
        "n": n,
        "policy_exact_accuracy": exact / n,
        "family_exact_accuracy": family_exact / n,
        "family_micro_precision": precision,
        "family_micro_recall": recall,
        "family_micro_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "family_mean_jaccard": float(np.mean(jaccards)),
        "direction_accuracy": direction_correct / n,
        "temporal_accuracy": temporal_correct / n,
        "max_hops_accuracy": hops_correct / n,
        "max_hops_mae": float(np.mean(hop_errors)),
        "target_path_policy_coverage": path_covered / n,
        "gold_shortest_path_policy_coverage": gold_path_covered / gold_path_total if gold_path_total else "",
        "gold_shortest_path_queries": gold_path_total,
        "schema_mask_count": schema_masks,
        "schema_mask_rate": schema_masks / n,
        "supervision_sources": json.dumps(dict(supervision_sources), sort_keys=True),
        "predicted_families": json.dumps(dict(predicted_families), sort_keys=True),
    }


def run(args: argparse.Namespace) -> None:
    checkpoint = shared_policy_checkpoint(args)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing frozen shared policy: {checkpoint}")
    with checkpoint.open("rb") as handle:
        payload = pickle.load(handle)
    model = SentenceTransformer(args.model, local_files_only=True)
    names = sorted(LOADERS) if args.datasets == "all" else [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    rows = []
    for name in names:
        print(f"policy validation {name}", flush=True)
        rows.append(evaluate_dataset(load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction), model, payload["policy"], args))
    output = OUT_DIR / "garden_shared_policy_validation_diagnostics.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps({
        "datasets": names,
        "split": "validation",
        "policy_checkpoint": str(checkpoint.relative_to(ROOT)),
        "validation_or_test_training": False,
        "output": str(output.relative_to(ROOT)),
    }, indent=2), encoding="utf-8")
    print(f"wrote {output} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--family-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    run(parser.parse_args())
