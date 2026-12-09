"""Query-geometry baselines for memory-aligned OOD detection."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_metrics import detection_metrics
from garden_protocol_validation_run import encode, snapshot_node_ids


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
FEATURE_DIR = OUT_DIR / "cpp-features"


def kth_cosine_distance(queries: np.ndarray, references: np.ndarray, k: int, batch_size: int = 1024) -> np.ndarray:
    if len(references) < k:
        raise ValueError(f"kNN requires at least {k} reference embeddings, got {len(references)}")
    queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    references = references / np.maximum(np.linalg.norm(references, axis=1, keepdims=True), 1e-12)
    result = np.empty(len(queries), dtype=np.float64)
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        similarities = queries[start:stop] @ references.T
        result[start:stop] = 1.0 - np.partition(similarities, -k, axis=1)[:, -k]
    return result


def cpp_semantic_scores(name: str, seed: int, eval_ids: list[str], feature_variant: str) -> dict[str, np.ndarray]:
    source = FEATURE_DIR / f"garden_features_{name}_seed{seed}{feature_variant}_reliability-features.csv"
    wanted = set(eval_ids)
    by_id = {}
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["architecture"] == "legacy" and row["policy"] == "fixed" and row["query_id"] in wanted:
                by_id[row["query_id"]] = (1.0 - float(row["f4"]), float(row["f19"]))
    missing = sorted(wanted - set(by_id))
    if missing:
        raise ValueError(f"C++ reliability-features output is missing validation queries for {name}: {missing[:3]}")
    return {
        "MaxSim": np.asarray([by_id[query_id][0] for query_id in eval_ids]),
        "Retrieval-Energy-normalized": np.asarray([by_id[query_id][1] for query_id in eval_ids]),
    }


def metric_row(name: str, method: str, labels: np.ndarray, scores: np.ndarray, train_n: int, split: str = "validation") -> dict[str, object]:
    return {
        "dataset": name,
        "method": method,
        "split": split,
        "n": len(labels),
        "train_n": train_n,
        "label_counts": json.dumps(dict(Counter("id" if value == 0 else "ood" for value in labels)), sort_keys=True),
        **detection_metrics(labels, scores),
    }


def recompute_score_metrics(score_path: Path) -> None:
    summary_path = score_path.with_name(score_path.name.replace("_scores.csv", ".csv"))
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        old_rows = list(csv.DictReader(handle))
    train_n = {(row["dataset"], row["method"]): int(row["train_n"]) for row in old_rows}
    with score_path.open("r", encoding="utf-8", newline="") as handle:
        score_rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in score_rows:
        grouped.setdefault((row["dataset"], row["method"]), []).append(row)
    rows = []
    for (dataset, method), items in sorted(grouped.items()):
        labels = np.asarray([int(item["label"]) for item in items], dtype=np.int64)
        scores = np.asarray([float(item["score"]) for item in items], dtype=np.float64)
        rows.append(metric_row(dataset, method, labels, scores, train_n[(dataset, method)]))
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"recomputed raw-score metrics {summary_path} rows={len(rows)}", flush=True)


def run(args: argparse.Namespace) -> None:
    if args.reuse_score_file:
        recompute_score_metrics(Path(args.reuse_score_file))
        return
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    model = SentenceTransformer(args.model, local_files_only=True)
    rows = []
    score_rows = []
    for name in names:
        print(f"KB geometry baselines {name}: loading", flush=True)
        bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
        train = sorted(bundle.metadata["split_indices"]["train"], key=lambda index: bundle.records[index].record_id)
        eval_split = args.eval_split
        evaluation = sorted(bundle.metadata["split_indices"][eval_split], key=lambda index: bundle.records[index].record_id)
        train_ids = [index for index in train if bundle.records[index].label.value == "id"]
        if len(train_ids) < args.knn_k:
            raise ValueError(f"{name} has too few train ID queries for kNN-IDQuery")
        query_indices = train + evaluation
        query_embeddings = encode(model, [bundle.records[index].query for index in query_indices], args.batch_size)
        train_matrix = query_embeddings[: len(train)]
        validation_matrix = query_embeddings[len(train) :]
        train_id_positions = [position for position, index in enumerate(train) if bundle.records[index].label.value == "id"]
        train_id_matrix = train_matrix[train_id_positions]
        validation_labels = np.asarray([0 if bundle.records[index].label.value == "id" else 1 for index in evaluation])
        validation_query_ids = [bundle.records[index].record_id for index in evaluation]

        print(f"KB geometry baselines {name}: collecting train-visible memory", flush=True)
        if bundle.metadata.get("memory_node_ids"):
            # Shared snapshots are identical for every query; traverse once.
            memory_node_ids = sorted(snapshot_node_ids(bundle, train[0]))
        else:
            memory_node_ids = sorted({node_id for index in train for node_id in snapshot_node_ids(bundle, index)})
        memory_embeddings = encode(
            model,
            [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in memory_node_ids],
            args.batch_size,
        )
        components = min(args.pca_components, memory_embeddings.shape[1], len(memory_embeddings) - 1)
        if components < 2:
            raise ValueError(f"{name} has too few train-visible memory nodes for PCA")
        pca = PCA(n_components=components, svd_solver="randomized", random_state=args.seed).fit(memory_embeddings)
        train_projected = pca.transform(train_id_matrix)
        validation_projected = pca.transform(validation_matrix)

        scores = {
            "kNN-IDQuery": kth_cosine_distance(validation_matrix, train_id_matrix, args.knn_k),
            "PCA-kNN": kth_cosine_distance(validation_projected, train_projected, args.knn_k),
        }
        covariance = LedoitWolf().fit(train_id_matrix)
        centered = validation_matrix - covariance.location_
        scores["Mahalanobis-shrinkage"] = np.einsum("ij,jk,ik->i", centered, covariance.precision_, centered)
        scores.update(cpp_semantic_scores(name, args.seed, validation_query_ids, args.feature_variant))
        for method, method_scores in scores.items():
            rows.append(metric_row(name, method, validation_labels, method_scores, len(train), eval_split))
            for query_id, label, score in zip(validation_query_ids, validation_labels, method_scores):
                score_rows.append({"dataset": name, "query_id": query_id, "label": int(label), "method": method, "score": float(score)})
        print(f"KB geometry baselines {name}: {eval_split}={len(evaluation)} memory_nodes={len(memory_node_ids)} PCs={components}", flush=True)

    suffix = f"_{args.output_tag}" if args.output_tag else ""
    output = OUT_DIR / f"garden_kb_geometry_baselines_{'-'.join(names)}{suffix}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    score_output = output.with_name(output.stem + "_scores.csv")
    with score_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0])); writer.writeheader(); writer.writerows(score_rows)
    output.with_suffix(".json").write_text(json.dumps({
        "datasets": names,
        "split": args.eval_split,
        "query_references": "train ID queries only",
        "pca_fit": "union of nodes visible in train snapshots only",
        "pca_components": args.pca_components,
        "knn_k": args.knn_k,
        "model": args.model,
        "synthetic_data": False,
        "validation_or_test_training": False,
        "output": str(output.relative_to(ROOT)),
    }, indent=2), encoding="utf-8")
    print(f"wrote {output} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="locomo,iirc")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--reuse-score-file")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    parser.add_argument("--feature-variant", default="")
    parser.add_argument("--output-tag", default="")
    run(parser.parse_args())
