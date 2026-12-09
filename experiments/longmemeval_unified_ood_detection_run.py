import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from datetime import datetime

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from garden_adaptive_core import (
    adaptive_component_selection_exhaustive,
    evaluate_auroc,
    fit_mc_dropout,
    incremental_ood_simulation,
    mc_dropout_scores,
    select_operating_threshold,
    select_garden_detector_family,
    update_ood_threshold_incremental,
)
from longmemeval_ood_detection_run import (
    ACQ_EXTERNAL_SEMANTIC_INDICES,
    ACQ_ENERGY_GAIN_INDICES,
    ACQ_GAIN_INDICES,
    ACQ_GRAPH_GAIN_INDICES,
    ACQ_SEMANTIC_AG_INDICES,
    ACQ_SEMANTIC_GAIN_INDICES,
    ACQ_TEMPORAL_GAIN_INDICES,
    ACQ_TRACE_AKA_INDICES,
    GRAPH_TEMP_FEATURE_INDICES,
    NEIGHBOR_FEATURE_INDICES,
    OUT_DIR,
    PROCESSED_DIR,
    SEMANTIC_FEATURE_INDICES,
    STRUCTURE_FEATURE_INDICES,
    TEMPORAL_FEATURE_INDICES,
    TEX_DATA,
    TRACE_FEATURE_INDICES,
    TRACE_NO_STRUCTURE_INDICES,
    TRACE_NO_TEMPORAL_INDICES,
    TRACE_STRUCT_TEMP_ONLY_INDICES,
    acquisition_boundary_contrast_feature_indices,
    acquisition_boundary_contrast_feature_names,
    acquisition_feature_names,
    acquisition_features,
    augment_acquisition_boundary_contrast,
    build_memory_record,
    choose_weights,
    encode_texts,
    energy_score,
    evaluate,
    fit_component_normalizer,
    fit_feature_normalizer,
    fit_lr_detector,
    fpr_at_95_tpr,
    garden_components,
    gnn_msp_score,
    gnnsafe_energy_score,
    graph_reachable_frontier_support,
    graph_neighbor_embeddings,
    iter_examples,
    lr_score,
    mahalanobis_fit,
    mahalanobis_score,
    mean_pool,
    normalize_components,
    retrieval_features,
    write_csv,
    write_text_replace,
)


def split_record_indices(n_records, seed, memory_fraction):
    if not 0.1 <= memory_fraction <= 0.9:
        raise ValueError("--memory-fraction must be between 0.1 and 0.9.")
    indices = list(range(n_records))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_memory = max(2, min(n_records - 2, int(round(n_records * memory_fraction))))
    return sorted(indices[:n_memory]), sorted(indices[n_memory:])


def split_pairs_by_type(pairs, seed, val_ratio):
    rng = random.Random(seed)
    by_type = {}
    for pair in pairs:
        by_type.setdefault(pair[1], []).append(pair)
    val_pairs = []
    test_pairs = []
    for typ, typ_pairs in sorted(by_type.items()):
        rng.shuffle(typ_pairs)
        if len(typ_pairs) < 2:
            raise ValueError(f"Need at least two pairs for type={typ}.")
        split = int(round(len(typ_pairs) * val_ratio))
        split = max(1, min(len(typ_pairs) - 1, split))
        val_pairs.extend(typ_pairs[:split])
        test_pairs.extend(typ_pairs[split:])
    rng.shuffle(val_pairs)
    rng.shuffle(test_pairs)
    return val_pairs, test_pairs


def combine_records(records, node_embs, record_indices):
    graph = nx.DiGraph()
    nodes = []
    emb_parts = []
    source_offsets = {}
    answer_node_indices = []
    for record_index in record_indices:
        record = records[record_index]
        offset = len(nodes)
        source_offsets[record_index] = offset
        for local_idx, node in enumerate(record["nodes"]):
            merged = dict(node)
            merged["source_record_index"] = int(record_index)
            merged["source_question_id"] = record["question_id"]
            merged["source_position"] = int(node.get("position", local_idx))
            merged["position"] = len(nodes)
            merged["node_id"] = f"global::{record_index}::{node.get('node_id', local_idx)}"
            graph.add_node(len(nodes), **merged)
            nodes.append(merged)
        for src, dst, data in record["graph"].edges(data=True):
            graph.add_edge(offset + src, offset + dst, **dict(data))
        for answer_idx in record.get("answer_node_indices", []):
            answer_node_indices.append(offset + answer_idx)
        emb_parts.append(node_embs[record_index])
    if not emb_parts:
        raise ValueError("Cannot build an empty unified memory graph.")
    node_emb = np.vstack(emb_parts).astype(np.float32)
    return (
        {
            "question_id": "longmemeval_unified_memory",
            "question": "",
            "question_date": "",
            "question_timestamp": None,
            "answer": "",
            "question_type": "unified_memory",
            "nodes": nodes,
            "answer_node_indices": answer_node_indices,
            "graph": graph,
            "source_record_indices": list(map(int, record_indices)),
            "source_offsets": source_offsets,
        },
        node_emb,
    )


def graph_neighbor_embeddings_with_progress(record, node_emb, label, progress_every=25000):
    graph = record["graph"]
    out = np.zeros_like(node_emb)
    total = len(node_emb)
    for i in range(total):
        neigh = set(graph.predecessors(i)) | set(graph.successors(i)) | {i}
        out[i] = node_emb[list(neigh)].mean(axis=0)
        if (i + 1) % progress_every == 0 or i + 1 == total:
            print(f"  {label}: neighbor embeddings {i + 1}/{total}", flush=True)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def query_support_to_nodes(query_embs, node_emb, top_k, label="current memory"):
    out = np.zeros(len(query_embs), dtype=np.float32)
    k = max(1, min(int(top_k), len(node_emb)))
    for qi, qe in enumerate(query_embs):
        sims = node_emb @ qe
        out[qi] = float(np.mean(np.sort(sims)[-k:]))
        if (qi + 1) % 50 == 0 or qi + 1 == len(query_embs):
            print(f"  {label}: query support {qi + 1}/{len(query_embs)}", flush=True)
    return out


def query_graph_semantic_support_with_progress(query_embs, node_embs, top_k, label):
    support = np.zeros((len(query_embs), len(node_embs)), dtype=np.float32)
    for qi, qe in enumerate(query_embs):
        for gi, nodes in enumerate(node_embs):
            sims = nodes @ qe
            k = min(top_k, len(sims))
            support[qi, gi] = float(np.mean(np.sort(sims)[-k:]))
        if (qi + 1) % 50 == 0 or qi + 1 == len(query_embs):
            print(f"  {label}: query-graph support {qi + 1}/{len(query_embs)}", flush=True)
    return support


def stack_with_progress(items, fn, label, progress_every=25):
    rows = []
    total = len(items)
    for idx, item in enumerate(items, 1):
        rows.append(fn(item))
        if idx % progress_every == 0 or idx == total:
            print(f"  {label}: {idx}/{total}", flush=True)
    return np.vstack(rows)


def assign_external_types(external_indices, current_support, close_threshold, far_threshold):
    external_indices = list(external_indices)
    by_support = sorted(external_indices, key=lambda idx: (float(current_support[idx]), idx))
    rank = {idx: pos for pos, idx in enumerate(by_support)}
    midpoint = len(by_support) / 2.0
    labels = {}
    for idx in external_indices:
        support = float(current_support[idx])
        if support >= close_threshold:
            labels[idx] = "joint_ood"
        elif support <= far_threshold:
            labels[idx] = "semantic_ood"
        elif rank[idx] >= midpoint:
            labels[idx] = "joint_ood"
        else:
            labels[idx] = "semantic_ood"
    counts = Counter(labels.values())
    if counts["joint_ood"] == 0 or counts["semantic_ood"] == 0:
        for pos, idx in enumerate(by_support):
            labels[idx] = "semantic_ood" if pos < len(by_support) // 2 else "joint_ood"
    return labels


def subsample_rows(matrix, limit, seed):
    if limit is None or limit <= 0 or len(matrix) <= limit:
        return matrix
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(matrix), size=limit, replace=False)
    return matrix[np.sort(indices)]


def cache_safe_name(value):
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value))


def embedding_fingerprint(records, model_name, granularity):
    digest = hashlib.sha1()
    digest.update(str(model_name).encode("utf-8"))
    digest.update(str(granularity).encode("utf-8"))
    for record in records:
        digest.update(record["question_id"].encode("utf-8"))
        digest.update(record["question"].encode("utf-8"))
        digest.update(str(len(record["nodes"])).encode("utf-8"))
        for node in record["nodes"]:
            digest.update(node["node_id"].encode("utf-8"))
            digest.update(node["text"].encode("utf-8"))
    return digest.hexdigest()


def unified_cache_path(prefix, payload, suffix=".npy"):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha1(encoded).hexdigest()[:16]
    cache_dir = PROCESSED_DIR / "unified_run_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{prefix}_{digest}{suffix}"


def load_or_compute_array(path, compute_fn, label, expected_shape=None):
    if path.exists():
        arr = np.load(path)
        if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
            raise ValueError(f"Cached {label} has shape {arr.shape}, expected {expected_shape}: {path}")
        print(f"  loaded cached {label}: {path}", flush=True)
        return arr.astype(np.float32, copy=False)
    arr = np.asarray(compute_fn(), dtype=np.float32)
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(f"Computed {label} has shape {arr.shape}, expected {expected_shape}.")
    np.save(path, arr)
    print(f"  cached {label}: {path}", flush=True)
    return arr


def load_or_compute_record_neighbor_embeddings(records, node_embs, args, embedding_cache_path):
    payload = {
        "kind": "record_neighbor_embeddings",
        "version": 1,
        "embedding_cache": embedding_cache_path,
        "model": args.model,
        "granularity": args.granularity,
        "records": len(records),
        "limit": args.limit,
    }
    cache_root = unified_cache_path("record_neighbors", payload, suffix="")
    cache_root.mkdir(parents=True, exist_ok=True)
    out = []
    for idx, (record, emb) in enumerate(zip(records, node_embs), 1):
        path = cache_root / f"record_{idx - 1:04d}.npy"
        if path.exists():
            nbr = np.load(path).astype(np.float32, copy=False)
            if nbr.shape != emb.shape:
                raise ValueError(f"Cached record neighbor embedding has shape {nbr.shape}, expected {emb.shape}: {path}")
        else:
            nbr = graph_neighbor_embeddings(record, emb).astype(np.float32)
            np.save(path, nbr)
        out.append(nbr)
        if idx % 50 == 0 or idx == len(records):
            print(f"  per-record neighbor embeddings {idx}/{len(records)}", flush=True)
    return out


def load_or_encode_embeddings(model, records, args):
    fingerprint = embedding_fingerprint(records, args.model, args.granularity)
    cache_root = Path(args.embedding_cache_dir) if args.embedding_cache_dir else PROCESSED_DIR / "embedding_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    limit_tag = "full" if args.limit is None else f"limit{args.limit}"
    cache_name = (
        f"unified_{cache_safe_name(args.model)}_{args.granularity}_{limit_tag}_"
        f"n{len(records)}_{fingerprint[:12]}"
    )
    cache_dir = cache_root / cache_name
    if args.refresh_embedding_cache:
        cache_dir = cache_root / f"{cache_name}_refresh{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    meta_path = cache_dir / "meta.json"
    if cache_dir.exists() and not args.refresh_embedding_cache:
        if not meta_path.exists():
            raise ValueError(f"Incomplete embedding cache without meta file: {cache_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_files = [cache_dir / f"nodes_{idx:04d}.npy" for idx in range(len(records))]
        if (
            meta.get("fingerprint") == fingerprint
            and meta.get("records") == len(records)
            and (cache_dir / "q_emb.npy").exists()
            and all(path.exists() for path in expected_files)
        ):
            print(f"  loaded embedding cache {cache_dir}", flush=True)
            q_emb = np.load(cache_dir / "q_emb.npy").astype(np.float32)
            node_embs = [np.load(path).astype(np.float32) for path in expected_files]
            spans = []
            offset = 0
            for emb in node_embs:
                spans.append((offset, offset + len(emb)))
                offset += len(emb)
            return q_emb, node_embs, [], spans, str(cache_dir)
        raise ValueError(f"Embedding cache is incomplete or stale: {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=False)
    q_emb = encode_texts(model, [record["question"] for record in records], args.batch_size)
    np.save(cache_dir / "q_emb.npy", q_emb.astype(np.float32))
    node_embs = [None for _ in records]
    spans = []
    offset = 0
    start_idx = 0
    total_nodes = sum(len(record["nodes"]) for record in records)
    encoded_nodes = 0
    while start_idx < len(records):
        chunk_texts = []
        chunk_counts = []
        end_idx = start_idx
        while end_idx < len(records) and (not chunk_texts or len(chunk_texts) < args.node_encode_chunk_texts):
            texts = [node["text"] for node in records[end_idx]["nodes"]]
            chunk_texts.extend(texts)
            chunk_counts.append(len(texts))
            end_idx += 1
        chunk_emb = encode_texts(model, chunk_texts, args.batch_size)
        chunk_offset = 0
        for record_idx, count in zip(range(start_idx, end_idx), chunk_counts):
            emb = chunk_emb[chunk_offset:chunk_offset + count].astype(np.float32)
            chunk_offset += count
            node_embs[record_idx] = emb
            np.save(cache_dir / f"nodes_{record_idx:04d}.npy", emb)
            spans.append((offset, offset + len(emb)))
            offset += len(emb)
            encoded_nodes += len(emb)
        print(f"  encoded node records {end_idx}/{len(records)} nodes {encoded_nodes}/{total_nodes}", flush=True)
        start_idx = end_idx
    meta = {
        "fingerprint": fingerprint,
        "model": args.model,
        "granularity": args.granularity,
        "records": len(records),
        "total_nodes": int(total_nodes),
        "node_encode_chunk_texts": int(args.node_encode_chunk_texts),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote embedding cache {cache_dir}", flush=True)
    return q_emb, node_embs, [], spans, str(cache_dir)


def build_unified_pairs(memory_indices, external_indices, external_types):
    pairs = [(int(idx), "id") for idx in memory_indices]
    pairs.extend((int(idx), external_types[idx]) for idx in external_indices)
    return pairs


def threshold_operating_metrics(scores, labels, threshold):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    preds = (scores >= float(threshold)).astype(np.int64)
    tp = float(((preds == 1) & (labels == 1)).sum())
    fp = float(((preds == 1) & (labels == 0)).sum())
    tn = float(((preds == 0) & (labels == 0)).sum())
    fn = float(((preds == 0) & (labels == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tnr = tn / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(labels) if len(labels) else 0.0
    return {
        "tpr": float(tpr),
        "fpr": float(fpr),
        "tnr": float(tnr),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def select_fpr_constrained_threshold(scores, labels, max_fpr=0.20):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if len(set(labels.tolist())) != 2:
        raise ValueError("FPR-constrained threshold selection requires both ID and OOD validation labels.")
    candidates = np.unique(scores).astype(np.float32).tolist()
    candidates.append(float(np.max(scores)) + 1e-6)
    best_key = None
    best_threshold = None
    best_metrics = None
    for threshold in candidates:
        metrics = threshold_operating_metrics(scores, labels, threshold)
        if metrics["fpr"] > max_fpr + 1e-12:
            continue
        key = (metrics["tpr"], -metrics["fpr"], metrics["balanced_accuracy"], metrics["accuracy"])
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_threshold is None:
        raise ValueError(f"No validation threshold satisfies FPR <= {max_fpr}.")
    return best_threshold, best_metrics


def fpr_constrained_operating_rows(validation_scores, validation_labels, test_scores, test_labels, max_fpr=0.20):
    validation_labels = np.asarray(validation_labels, dtype=np.int64)
    test_labels = np.asarray(test_labels, dtype=np.int64)
    rows = []
    for method, val_scores in validation_scores.items():
        if method not in test_scores:
            raise ValueError(f"Missing test scores for operating method '{method}'.")
        threshold, val_metrics = select_fpr_constrained_threshold(val_scores, validation_labels, max_fpr=max_fpr)
        test_metrics = threshold_operating_metrics(test_scores[method], test_labels, threshold)
        rows.append(
            {
                "method": method,
                "protocol": f"validation_fpr_le_{max_fpr:.2f}",
                "threshold": float(threshold),
                "validation_tpr": val_metrics["tpr"],
                "validation_fpr": val_metrics["fpr"],
                "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
                "test_tpr": test_metrics["tpr"],
                "test_fpr": test_metrics["fpr"],
                "test_balanced_accuracy": test_metrics["balanced_accuracy"],
                "test_accuracy": test_metrics["accuracy"],
                "test_queries": int(len(test_labels)),
                "test_id": int((test_labels == 0).sum()),
                "test_ood": int((test_labels == 1).sum()),
                "test_tp": test_metrics["tp"],
                "test_fp": test_metrics["fp"],
                "test_tn": test_metrics["tn"],
                "test_fn": test_metrics["fn"],
            }
        )
    return rows


def threshold_update_pilot_rows(validation_scores, validation_labels, test_scores, test_labels, batch_size=20, max_window=1000):
    val_scores = np.asarray(validation_scores, dtype=np.float32)
    val_labels = np.asarray(validation_labels, dtype=np.int64)
    scores = np.asarray(test_scores, dtype=np.float32)
    labels = np.asarray(test_labels, dtype=np.int64)
    if len(scores) != len(labels):
        raise ValueError("Threshold pilot needs aligned test scores and labels.")
    if len(set(val_labels.tolist())) != 2 or len(set(labels.tolist())) != 2:
        raise ValueError("Threshold pilot requires both ID and OOD labels.")

    static_threshold = select_operating_threshold(val_scores, val_labels)

    def metrics(preds):
        preds = np.asarray(preds, dtype=np.int64)
        tp = float(((preds == 1) & (labels == 1)).sum())
        fp = float(((preds == 1) & (labels == 0)).sum())
        tn = float(((preds == 0) & (labels == 0)).sum())
        fn = float(((preds == 0) & (labels == 1)).sum())
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        acc = (tp + tn) / len(labels) if len(labels) else 0.0
        return tpr, fpr, acc

    def summarize(name, preds, thresholds, final_threshold, updates):
        tpr, fpr, acc = metrics(preds)
        thresholds = np.asarray(thresholds, dtype=np.float32)
        if len(thresholds) > 1:
            movement = float(np.mean(np.abs(np.diff(thresholds))))
            threshold_std = float(np.std(thresholds))
            threshold_range = float(np.max(thresholds) - np.min(thresholds))
        else:
            movement = 0.0
            threshold_std = 0.0
            threshold_range = 0.0
        return {
            "method": "GARDEN",
            "update_rule": name,
            "stream_auroc": float(roc_auc_score(labels, scores)),
            "initial_threshold": float(static_threshold),
            "final_threshold": float(final_threshold),
            "tpr": float(tpr),
            "fpr": float(fpr),
            "accuracy": float(acc),
            "threshold_std": threshold_std,
            "mean_abs_threshold_delta": movement,
            "threshold_range": threshold_range,
            "updates": int(updates),
            "test_queries": int(len(labels)),
        }

    rows = []
    static_preds = (scores >= static_threshold).astype(np.int64)
    rows.append(summarize("static", static_preds, [static_threshold], static_threshold, 0))

    strategies = {
        "sliding_accept": {
            "threshold": float(static_threshold),
            "window_scores": val_scores[-max_window:].copy(),
            "window_labels": val_labels[-max_window:].copy(),
            "preds": [],
            "thresholds": [],
            "updates": 0,
        },
        "full_history_reselect": {
            "threshold": float(static_threshold),
            "window_scores": val_scores.copy(),
            "window_labels": val_labels.copy(),
            "preds": [],
            "thresholds": [],
            "updates": 0,
        },
        "ema_reselect": {
            "threshold": float(static_threshold),
            "window_scores": val_scores[-max_window:].copy(),
            "window_labels": val_labels[-max_window:].copy(),
            "preds": [],
            "thresholds": [],
            "updates": 0,
        },
    }
    ema_alpha = 0.20

    for start in range(0, len(scores), batch_size):
        end = min(start + batch_size, len(scores))
        batch_s = scores[start:end]
        batch_y = labels[start:end]
        for name, state in strategies.items():
            threshold = float(state["threshold"])
            state["thresholds"].append(threshold)
            state["preds"].extend((batch_s >= threshold).astype(np.int64).tolist())
            if name == "sliding_accept":
                new_threshold, new_scores, new_labels = update_ood_threshold_incremental(
                    state["window_scores"],
                    state["window_labels"],
                    threshold,
                    batch_s,
                    batch_y,
                    max_window=max_window,
                )
                if float(new_threshold) != threshold:
                    state["updates"] += 1
                state["threshold"] = float(new_threshold)
                state["window_scores"] = new_scores
                state["window_labels"] = new_labels
            elif name == "full_history_reselect":
                updated_scores = np.concatenate([state["window_scores"], batch_s])
                updated_labels = np.concatenate([state["window_labels"], batch_y])
                new_threshold = select_operating_threshold(updated_scores, updated_labels)
                if float(new_threshold) != threshold:
                    state["updates"] += 1
                state["threshold"] = float(new_threshold)
                state["window_scores"] = updated_scores
                state["window_labels"] = updated_labels
            elif name == "ema_reselect":
                updated_scores = np.concatenate([state["window_scores"], batch_s])
                updated_labels = np.concatenate([state["window_labels"], batch_y])
                if len(updated_scores) > max_window:
                    updated_scores = updated_scores[-max_window:]
                    updated_labels = updated_labels[-max_window:]
                candidate_threshold = select_operating_threshold(updated_scores, updated_labels)
                new_threshold = (1.0 - ema_alpha) * threshold + ema_alpha * float(candidate_threshold)
                if float(new_threshold) != threshold:
                    state["updates"] += 1
                state["threshold"] = float(new_threshold)
                state["window_scores"] = updated_scores
                state["window_labels"] = updated_labels

    for name, state in strategies.items():
        rows.append(
            summarize(
                name,
                state["preds"],
                state["thresholds"],
                state["threshold"],
                state["updates"],
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--granularity", choices=["turn", "session", "hybrid"], default="turn")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--val-ratio", type=float, default=0.7)
    parser.add_argument("--close-threshold", type=float, default=0.55)
    parser.add_argument("--far-threshold", type=float, default=0.25)
    parser.add_argument("--anchor-k", type=int, default=5)
    parser.add_argument("--hard-top-k", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument(
        "--structure-score", choices=["local_absence", "local_gap", "dispersion", "hybrid"], default="local_absence"
    )
    parser.add_argument(
        "--edge-policy", choices=["typed", "untyped", "temporal_only", "relation_only"], default="typed"
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--mahalanobis-node-limit", type=int, default=20000)
    parser.add_argument("--embedding-cache-dir", default=None)
    parser.add_argument("--refresh-embedding-cache", action="store_true")
    parser.add_argument("--node-encode-chunk-texts", type=int, default=4096)
    parser.add_argument(
        "--selection-criterion",
        choices=["failure_balanced", "joint_weighted", "overall"],
        default="joint_weighted",
        help="Validation objective for ACA pruning and detector-capacity audit.",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Only score GARDEN and TRACE-AKA for fast method diagnostics.",
    )
    parser.add_argument(
        "--diagnostic-rc",
        action="store_true",
        help="Report reachability-constrained frontier support diagnostics without promoting them to paper data.",
    )
    parser.add_argument(
        "--operating-max-fpr",
        type=float,
        default=0.20,
        help="Validation FPR cap for operating-point threshold selection.",
    )
    parser.add_argument("--promote", action="store_true", help="Write the unified output files to the results directory.")
    args = parser.parse_args()

    start = time.time()
    print("[1/8] Loading LongMemEval-S cleaned dataset", flush=True)
    records = [build_memory_record(ex, granularity=args.granularity) for ex in iter_examples(args.limit)]
    print(f"records={len(records)}", flush=True)

    print("[2/8] Loading sentence encoder", flush=True)
    model = SentenceTransformer(args.model, local_files_only=True)

    print("[3/8] Encoding queries and memory nodes", flush=True)
    q_emb, node_embs, all_node_texts, spans, embedding_cache_path = load_or_encode_embeddings(model, records, args)
    nbr_embs = load_or_compute_record_neighbor_embeddings(records, node_embs, args, embedding_cache_path)

    print("[4/8] Building unified current-memory graph", flush=True)
    memory_indices, external_indices = split_record_indices(len(records), args.seed, args.memory_fraction)
    current_record, current_node_emb = combine_records(records, node_embs, memory_indices)
    print(
        f"  unified graph nodes={len(current_record['nodes'])} edges={current_record['graph'].number_of_edges()}",
        flush=True,
    )
    current_nbr_cache = unified_cache_path(
        "current_neighbors",
        {
            "kind": "current_neighbors",
            "version": 1,
            "embedding_cache": embedding_cache_path,
            "memory_indices": memory_indices,
            "nodes": len(current_node_emb),
            "edges": current_record["graph"].number_of_edges(),
        },
    )
    current_nbr_emb = load_or_compute_array(
        current_nbr_cache,
        lambda: graph_neighbor_embeddings_with_progress(current_record, current_node_emb, "unified current graph"),
        "unified current graph neighbor embeddings",
        expected_shape=current_node_emb.shape,
    )
    external_node_embs = [node_embs[idx] for idx in external_indices]
    external_nbr_embs = [nbr_embs[idx] for idx in external_indices]
    current_support_cache = unified_cache_path(
        "current_support",
        {
            "kind": "current_support",
            "version": 1,
            "embedding_cache": embedding_cache_path,
            "memory_indices": memory_indices,
            "queries": len(q_emb),
            "hard_top_k": args.hard_top_k,
        },
    )
    current_support = load_or_compute_array(
        current_support_cache,
        lambda: query_support_to_nodes(q_emb, current_node_emb, args.hard_top_k, label="unified current graph"),
        "unified current graph query-support vector",
        expected_shape=(len(q_emb),),
    )
    external_types = assign_external_types(external_indices, current_support, args.close_threshold, args.far_threshold)
    pairs = build_unified_pairs(memory_indices, external_indices, external_types)
    val_pairs, test_pairs = split_pairs_by_type(pairs, args.seed, args.val_ratio)
    print(
        "memory_records={} external_records={} current_nodes={} pairs={} val={} test={} types={}".format(
            len(memory_indices),
            len(external_indices),
            len(current_record["nodes"]),
            len(pairs),
            len(val_pairs),
            len(test_pairs),
            Counter(pair[1] for pair in pairs),
        ),
        flush=True,
    )

    print("[5/8] Writing processed unified metadata", flush=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "protocol": "unified_memory",
        "records": len(records),
        "memory_records": len(memory_indices),
        "external_records": len(external_indices),
        "current_nodes": len(current_record["nodes"]),
        "current_edges": current_record["graph"].number_of_edges(),
        "model": args.model,
        "granularity": args.granularity,
        "structure_score": args.structure_score,
        "edge_policy": args.edge_policy,
        "seed": args.seed,
        "note": (
            "Unified LongMemEval protocol: one current-memory graph is built from the memory split; "
            "ID queries come from records represented in that graph, and OOD queries come from withheld records."
        ),
        "embedding_cache": embedding_cache_path,
    }
    write_text_replace(PROCESSED_DIR / "metadata_unified.json", json.dumps(metadata, indent=2))

    print("[6/8] Fitting baselines and ACA validators", flush=True)
    if args.compare_only:
        mean, precision = None, None
    else:
        maha_nodes = subsample_rows(current_node_emb, args.mahalanobis_node_limit, args.seed)
        mean, precision = mahalanobis_fit(maha_nodes)

    def raw_components_for_query(qi):
        qe = q_emb[qi]
        sims = current_node_emb @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        return garden_components(
            qe,
            current_node_emb,
            current_nbr_emb,
            current_record,
            anchors,
            args.cutoff,
            args.anchor_k,
            args.temperature,
            args.structure_score,
            args.edge_policy,
        )

    def memory_features_for_query(qi):
        qe = q_emb[qi]
        sims = current_node_emb @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        return retrieval_features(
            records[qi],
            current_record,
            qe,
            current_node_emb,
            current_nbr_emb,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )

    def rc_component_features_for_query(qi):
        qe = q_emb[qi]
        sims = current_node_emb @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        support = graph_reachable_frontier_support(
            current_record,
            sims,
            anchors,
            args.cutoff,
            args.anchor_k,
            args.edge_policy,
        )
        frontier_absence = 1.0 - support["frontier_topk_support"]
        return (
            np.asarray(
                [
                    frontier_absence,
                    support["frontier_deficit"],
                ],
                dtype=np.float32,
            ),
            support,
        )

    external_support_cache = unified_cache_path(
        "external_support",
        {
            "kind": "external_support",
            "version": 1,
            "embedding_cache": embedding_cache_path,
            "external_indices": external_indices,
            "queries": len(q_emb),
            "hard_top_k": args.hard_top_k,
        },
    )
    external_support = load_or_compute_array(
        external_support_cache,
        lambda: query_graph_semantic_support_with_progress(q_emb, external_node_embs, args.hard_top_k, "withheld pool"),
        "withheld pool query-support matrix",
        expected_shape=(len(q_emb), len(external_node_embs)),
    )

    def best_external_record(qi):
        col = int(np.argmax(external_support[qi]))
        return col, external_indices[col]

    def acquisition_features_for_query(qi, memory_feats=None):
        if memory_feats is None:
            memory_feats = memory_features_for_query(qi)
        ext_col, ext_record_idx = best_external_record(qi)
        qe = q_emb[qi]
        ext_nodes = external_node_embs[ext_col]
        ext_nbr = external_nbr_embs[ext_col]
        ext_sims = ext_nodes @ qe
        ext_anchors = np.argsort(-ext_sims)[: args.anchor_k].tolist()
        external_feats = retrieval_features(
            records[qi],
            records[ext_record_idx],
            qe,
            ext_nodes,
            ext_nbr,
            ext_anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        return acquisition_features(memory_feats, external_feats), ext_record_idx, external_feats

    val_qindices = [pair[0] for pair in val_pairs]
    val_labels = np.asarray([0 if pair[1] == "id" else 1 for pair in val_pairs], dtype=np.int64)
    val_types = [pair[1] for pair in val_pairs]
    if args.compare_only:
        normalizer = None
        weights = weights_no_struct = weights_no_nbr = None
    else:
        val_components = stack_with_progress(val_qindices, raw_components_for_query, "validation raw components")
        normalizer = fit_component_normalizer(val_components)
        val_components_norm = normalize_components(val_components, normalizer)
        weights = choose_weights(val_labels, val_components_norm)
        weights_no_struct = choose_weights(val_labels, val_components_norm, fixed_zero={1})
        weights_no_nbr = choose_weights(val_labels, val_components_norm, fixed_zero={2})
        print(f"selected_weights alpha,beta,gamma={weights}", flush=True)

    val_features = stack_with_progress(val_qindices, memory_features_for_query, "validation memory features")
    val_acq_features = stack_with_progress(
        list(zip(val_qindices, val_features)),
        lambda item: acquisition_features_for_query(item[0], item[1])[0],
        "validation acquisition features",
    )
    feature_normalizer = fit_feature_normalizer(val_features)
    acq_feature_normalizer = fit_feature_normalizer(val_acq_features)
    garden_val_acq_features = augment_acquisition_boundary_contrast(val_acq_features)
    boundary_contrast_indices = acquisition_boundary_contrast_feature_indices(val_acq_features.shape[1])

    acq_components = {
        "semantic": SEMANTIC_FEATURE_INDICES,
        "neighbor": NEIGHBOR_FEATURE_INDICES,
        "structure": STRUCTURE_FEATURE_INDICES,
        "temporal": TEMPORAL_FEATURE_INDICES,
        "energy_gain": ACQ_ENERGY_GAIN_INDICES,
        "semantic_gain": ACQ_SEMANTIC_GAIN_INDICES,
        "graph_gain": ACQ_GRAPH_GAIN_INDICES,
        "temporal_gain": ACQ_TEMPORAL_GAIN_INDICES,
        "external_semantic": ACQ_EXTERNAL_SEMANTIC_INDICES,
        "boundary_contrast": boundary_contrast_indices,
    }
    evidence_union_heads = {
        "semantic": SEMANTIC_FEATURE_INDICES,
        "boundary": sorted(
            set(NEIGHBOR_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES)
        ),
        "external": sorted(
            set(
                ACQ_EXTERNAL_SEMANTIC_INDICES
                + ACQ_ENERGY_GAIN_INDICES
                + ACQ_SEMANTIC_GAIN_INDICES
                + ACQ_GRAPH_GAIN_INDICES
                + ACQ_TEMPORAL_GAIN_INDICES
                + boundary_contrast_indices
            )
        ),
    }
    evidence_margin_specs = {
        "semantic": [(0, 1), (4, -1), (5, -1), (8, -1), (9, -1), (13, -1)],
        "boundary": [(1, 1), (2, 1), (3, 1), (7, -1), (10, 1), (11, 1), (12, -1)],
        "external": (
            [(14, -1), (18, 1), (19, 1), (23, 1), (27, 1)]
            + [(idx, 1) for idx in ACQ_ENERGY_GAIN_INDICES + ACQ_SEMANTIC_GAIN_INDICES + ACQ_GRAPH_GAIN_INDICES + ACQ_TEMPORAL_GAIN_INDICES]
            + [(idx, 1) for idx in boundary_contrast_indices]
        ),
    }
    aca_names, aca_indices, aca_score, aca_history = adaptive_component_selection_exhaustive(
        garden_val_acq_features, val_labels, val_types, acq_components, base="auto", criterion=args.selection_criterion
    )
    print(f"ACA selected components: {aca_names} (val_score={aca_score:.4f})", flush=True)
    for step_name, step_score in aca_history:
        print(f"  ACA step: +{step_name} -> score={step_score:.4f}", flush=True)
    selection_margin = 0.01
    garden_score_fn, garden_selection, garden_candidate_metrics = select_garden_detector_family(
        garden_val_acq_features,
        val_labels,
        val_types,
        acq_components,
        aca_names,
        aca_indices,
        criterion=args.selection_criterion,
        selection_margin=selection_margin,
        evidence_union_heads=None,
        evidence_margin_specs=None,
    )
    for cand_name, cand in garden_candidate_metrics.items():
        print(
            f"[GARDEN] candidate={cand_name} selection={cand['selection_score']:.4f} "
            f"overall={cand['overall_auroc']:.4f} joint={cand['joint_ood_auroc']:.4f}",
            flush=True,
        )
    print(
        f"[GARDEN] selected={garden_selection['key']} "
        f"margin={garden_selection['selection_margin']:.4f}",
        flush=True,
    )

    lr_trace_aka = fit_lr_detector(val_acq_features, val_labels, ACQ_TRACE_AKA_INDICES)
    if args.compare_only:
        mc_dropout_model = None
        knn_id_model = None
    else:
        mc_dropout_model = fit_mc_dropout(
            garden_val_acq_features,
            val_labels,
            list(range(len(val_labels))),
            garden_selection["feature_indices"],
            seed=args.seed,
            hidden_dim=32,
            dropout_p=0.2,
            epochs=120,
            lr=0.003,
        )
        lr_trace = fit_lr_detector(val_features, val_labels, TRACE_FEATURE_INDICES)
        lr_semantic = fit_lr_detector(val_features, val_labels, SEMANTIC_FEATURE_INDICES)
        lr_trace_no_structure = fit_lr_detector(val_features, val_labels, TRACE_NO_STRUCTURE_INDICES)
        lr_trace_no_temporal = fit_lr_detector(val_features, val_labels, TRACE_NO_TEMPORAL_INDICES)
        lr_trace_struct_temp_only = fit_lr_detector(val_features, val_labels, TRACE_STRUCT_TEMP_ONLY_INDICES)
        lr_graph_full = fit_lr_detector(val_features, val_labels)
        lr_semantic_ag = fit_lr_detector(val_acq_features, val_labels, ACQ_SEMANTIC_AG_INDICES)
        lr_external_semantic = fit_lr_detector(val_acq_features, val_labels, ACQ_EXTERNAL_SEMANTIC_INDICES)
        lr_ag_only = fit_lr_detector(val_acq_features, val_labels, ACQ_GAIN_INDICES)

        val_id_qindices = [pair[0] for pair in val_pairs if pair[1] == "id"]
        if len(val_id_qindices) < 2:
            raise ValueError("KNN-IDQuery baseline requires at least two validation ID queries.")
        knn_id_model = NearestNeighbors(n_neighbors=max(1, min(args.knn_k, len(val_id_qindices))), metric="cosine")
        knn_id_model.fit(q_emb[val_id_qindices])

    print("[7/8] Scoring unified test queries", flush=True)
    labels = []
    types = []
    if args.compare_only:
        method_scores = {"GARDEN": [], "TRACE-AKA": []}
    else:
        method_scores = {
            "Energy": [],
            "Mahalanobis": [],
            "GNN-MSP": [],
            "GNNSafe-Energy": [],
            "KNN-IDQuery": [],
            "GARDEN": [],
            "GARDEN-raw": [],
            "GARDEN-no-struct": [],
            "GARDEN-no-nbr": [],
            "MaxSim": [],
            "TopKMean": [],
            "Neighbor-Energy": [],
            "TRACE-semantic": [],
            "TRACE": [],
            "TRACE-no-structure": [],
            "TRACE-no-temporal": [],
            "TRACE-struct-temp-only": [],
            "Graph-LR-full": [],
            "External-MaxSim": [],
            "External-TopKMean": [],
            "Acquisition-Gain": [],
            "External-semantic-LR": [],
            "TRACE-semantic+AG": [],
            "TRACE-AKA": [],
            "TRACE-AKA-gain-only": [],
        }
    if args.diagnostic_rc:
        method_scores.update(
            {
                "RC-kNN-Frontier": [],
                "RC-kNN-Deficit": [],
            }
        )
    test_features = []
    test_acq_features = []
    test_garden_features = []
    external_choice_rows = []
    for idx, (qi, typ) in enumerate(test_pairs, 1):
        qe = q_emb[qi]
        sims = current_node_emb @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        labels.append(0 if typ == "id" else 1)
        types.append(typ)
        if not args.compare_only:
            energy = energy_score(qe, current_node_emb, args.temperature)
            maha = mahalanobis_score(qe, mean, precision)
            msp = gnn_msp_score(qe, current_nbr_emb)
            gnnsafe = gnnsafe_energy_score(qe, current_node_emb, current_record, args.temperature, args.edge_policy)
            knn_dist = float(knn_id_model.kneighbors(qe.reshape(1, -1))[0].mean())
            raw_components = garden_components(
                qe,
                current_node_emb,
                current_nbr_emb,
                current_record,
                anchors,
                args.cutoff,
                args.anchor_k,
                args.temperature,
                args.structure_score,
                args.edge_policy,
            )
            components_norm = normalize_components(raw_components, normalizer)
            garden_raw = float(components_norm @ np.asarray(weights, dtype=np.float32))
            garden_no_struct = float(components_norm @ np.asarray(weights_no_struct, dtype=np.float32))
            garden_no_nbr = float(components_norm @ np.asarray(weights_no_nbr, dtype=np.float32))
        feats = retrieval_features(
            records[qi],
            current_record,
            qe,
            current_node_emb,
            current_nbr_emb,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        acq_feats, ext_idx, external_feats = acquisition_features_for_query(qi, feats)
        garden_feats = augment_acquisition_boundary_contrast(acq_feats.reshape(1, -1))
        garden_aca = float(garden_score_fn(garden_feats)[0])
        test_features.append(feats)
        test_acq_features.append(acq_feats)
        test_garden_features.append(garden_feats.reshape(-1))
        method_scores["GARDEN"].append(garden_aca)
        if not args.compare_only:
            method_scores["Energy"].append(energy)
            method_scores["Mahalanobis"].append(maha)
            method_scores["GNN-MSP"].append(msp)
            method_scores["GNNSafe-Energy"].append(gnnsafe)
            method_scores["KNN-IDQuery"].append(knn_dist)
            method_scores["GARDEN-raw"].append(garden_raw)
            method_scores["GARDEN-no-struct"].append(garden_no_struct)
            method_scores["GARDEN-no-nbr"].append(garden_no_nbr)
            method_scores["MaxSim"].append(-float(feats[4]))
            method_scores["TopKMean"].append(-float(feats[5]))
            method_scores["Neighbor-Energy"].append(float(feats[1]))
            method_scores["External-MaxSim"].append(float(external_feats[4]))
            method_scores["External-TopKMean"].append(float(external_feats[5]))
            method_scores["Acquisition-Gain"].append(float(acq_feats[29]))
        if args.diagnostic_rc:
            rc_feature_row, rc_support = rc_component_features_for_query(qi)
            frontier_absence = float(rc_feature_row[0])
            boundary_gap = float(rc_feature_row[1])
            method_scores["RC-kNN-Frontier"].append(frontier_absence)
            method_scores["RC-kNN-Deficit"].append(boundary_gap)
        else:
            rc_feature_row, rc_support = None, None
        external_choice_rows.append(
            {
                "query_record": records[qi]["question_id"],
                "type": typ,
                "label": 0 if typ == "id" else 1,
                "selected_external_record": records[ext_idx]["question_id"],
                "selected_external_is_query_record": int(ext_idx == qi),
                "current_topk_support": float(current_support[qi]),
                "external_topk_support": float(external_support[qi, external_indices.index(ext_idx)]),
                "memory_max_sim": float(feats[4]),
                "external_max_sim": float(external_feats[4]),
                "garden": garden_aca,
                "rc_frontier_absence": "" if rc_feature_row is None else float(rc_feature_row[0]),
                "rc_deficit": "" if rc_feature_row is None else float(rc_feature_row[1]),
                "rc_frontier_topk_support": "" if rc_support is None else rc_support["frontier_topk_support"],
                "rc_frontier_size": "" if rc_support is None else rc_support["frontier_size"],
            }
        )
        if idx % 50 == 0:
            print(f"  scored {idx}/{len(test_pairs)}", flush=True)

    test_features = np.vstack(test_features)
    test_acq_features = np.vstack(test_acq_features)
    test_garden_features = np.vstack(test_garden_features)
    trace_aka_scores = lr_score(lr_trace_aka, test_acq_features)
    method_scores["TRACE-AKA"] = trace_aka_scores.tolist()
    if not args.compare_only:
        semantic_lr_scores = lr_score(lr_semantic, test_features)
        trace_scores = lr_score(lr_trace, test_features)
        trace_no_structure_scores = lr_score(lr_trace_no_structure, test_features)
        trace_no_temporal_scores = lr_score(lr_trace_no_temporal, test_features)
        trace_struct_temp_only_scores = lr_score(lr_trace_struct_temp_only, test_features)
        graph_full_scores = lr_score(lr_graph_full, test_features)
        semantic_ag_scores = lr_score(lr_semantic_ag, test_acq_features)
        external_semantic_scores = lr_score(lr_external_semantic, test_acq_features)
        ag_only_scores = lr_score(lr_ag_only, test_acq_features)
        test_mc_mean, test_mc_var, test_mc_entropy = mc_dropout_scores(mc_dropout_model, test_garden_features, samples=30)
        method_scores["TRACE-semantic"] = semantic_lr_scores.tolist()
        method_scores["TRACE"] = trace_scores.tolist()
        method_scores["TRACE-no-structure"] = trace_no_structure_scores.tolist()
        method_scores["TRACE-no-temporal"] = trace_no_temporal_scores.tolist()
        method_scores["TRACE-struct-temp-only"] = trace_struct_temp_only_scores.tolist()
        method_scores["Graph-LR-full"] = graph_full_scores.tolist()
        method_scores["External-semantic-LR"] = external_semantic_scores.tolist()
        method_scores["TRACE-semantic+AG"] = semantic_ag_scores.tolist()
        method_scores["TRACE-AKA-gain-only"] = ag_only_scores.tolist()

    operating_val_scores = {
        "GARDEN": garden_score_fn(garden_val_acq_features),
        "TRACE-AKA": lr_score(lr_trace_aka, val_acq_features),
    }
    operating_test_scores = {
        "GARDEN": np.asarray(method_scores["GARDEN"], dtype=np.float32),
        "TRACE-AKA": np.asarray(method_scores["TRACE-AKA"], dtype=np.float32),
    }
    operating_rows = fpr_constrained_operating_rows(
        operating_val_scores,
        val_labels,
        operating_test_scores,
        np.asarray(labels, dtype=np.int64),
        max_fpr=args.operating_max_fpr,
    )

    print("[8/8] Evaluating and writing unified outputs", flush=True)
    rows = evaluate(labels, types, method_scores)
    for row in rows:
        print(row, flush=True)
    for row in operating_rows:
        print(row, flush=True)
    if args.compare_only:
        unc_rows = None
        inc_rows = None
    else:
        unc_rows = [
            {
                "method": "GARDEN-UQ",
                **evaluate(labels, types, {"GARDEN-UQ": test_mc_mean.tolist()})[0],
                "mean_variance": float(np.mean(test_mc_var)),
                "mean_entropy": float(np.mean(test_mc_entropy)),
                "test_pairs": len(test_pairs),
            }
        ]
        incremental_methods = {
            "GARDEN": method_scores["GARDEN"],
            "TRACE-AKA": method_scores["TRACE-AKA"],
        }
        incremental_val_scores = {
            "GARDEN": garden_score_fn(garden_val_acq_features),
            "TRACE-AKA": lr_score(lr_trace_aka, val_acq_features),
        }
        inc_rows = incremental_ood_simulation(
            incremental_methods,
            np.asarray(labels),
            list(range(len(labels))),
            validation_scores=incremental_val_scores,
            validation_labels=val_labels,
            batch_size=max(20, len(labels) // 10),
            max_window=1000,
        )
        threshold_pilot_rows = threshold_update_pilot_rows(
            incremental_val_scores["GARDEN"],
            val_labels,
            method_scores["GARDEN"],
            np.asarray(labels),
            batch_size=max(20, len(labels) // 10),
            max_window=1000,
        )

    config = vars(args)
    config.update(
        {
            "protocol": "unified_memory",
            "memory_records": len(memory_indices),
            "external_records": len(external_indices),
            "current_nodes": len(current_record["nodes"]),
            "current_edges": current_record["graph"].number_of_edges(),
            "pair_type_counts": dict(Counter(pair[1] for pair in pairs)),
            "val_type_counts": dict(Counter(pair[1] for pair in val_pairs)),
            "test_type_counts": dict(Counter(pair[1] for pair in test_pairs)),
            "weights": None if weights is None else list(map(float, weights)),
            "weights_no_struct": None if weights_no_struct is None else list(map(float, weights_no_struct)),
            "weights_no_nbr": None if weights_no_nbr is None else list(map(float, weights_no_nbr)),
            "aca_selected_components": aca_names,
            "aca_selected_indices": list(map(int, aca_indices)),
            "aca_score": float(aca_score),
            "garden_selector": garden_selection["key"],
            "garden_selector_label": garden_selection["label"],
            "garden_selection_margin": selection_margin,
            "garden_selected_feature_indices": garden_selection["feature_indices"],
            "garden_candidate_metrics": garden_candidate_metrics,
            "operating_max_fpr": args.operating_max_fpr,
            "component_normalizer_mean": None if normalizer is None else list(map(float, normalizer[0])),
            "component_normalizer_std": None if normalizer is None else list(map(float, normalizer[1])),
            "lr_feature_names": [
                "energy",
                "neighbor_energy",
                "gnn_msp",
                "structure_score",
                "max_sim",
                "topk_sim_mean",
                "topk_sim_std",
                "max_neighbor_sim",
                "max_token_coverage",
                "topk_token_coverage",
                "min_date_gap_log1p",
                "mean_date_gap_log1p",
                "top_edge_density",
                "top_sim01_mean",
            ],
            "semantic_lr_feature_indices": SEMANTIC_FEATURE_INDICES,
            "neighbor_lr_feature_indices": NEIGHBOR_FEATURE_INDICES,
            "structure_lr_feature_indices": STRUCTURE_FEATURE_INDICES,
            "temporal_lr_feature_indices": TEMPORAL_FEATURE_INDICES,
            "graph_temp_feature_indices": GRAPH_TEMP_FEATURE_INDICES,
            "trace_feature_indices": TRACE_FEATURE_INDICES,
            "trace_no_structure_feature_indices": TRACE_NO_STRUCTURE_INDICES,
            "trace_no_temporal_feature_indices": TRACE_NO_TEMPORAL_INDICES,
            "trace_struct_temp_only_feature_indices": TRACE_STRUCT_TEMP_ONLY_INDICES,
            "acquisition_feature_names": acquisition_feature_names(),
            "garden_feature_names": acquisition_feature_names() + acquisition_boundary_contrast_feature_names(),
            "garden_boundary_contrast_feature_indices": boundary_contrast_indices,
            "garden_evidence_union_semantic_head_indices": None,
            "garden_evidence_union_boundary_head_indices": None,
            "garden_evidence_union_external_head_indices": None,
            "garden_evidence_margin_specs": None,
            "acquisition_gain_feature_indices": ACQ_GAIN_INDICES,
            "acquisition_energy_gain_feature_indices": ACQ_ENERGY_GAIN_INDICES,
            "acquisition_semantic_gain_feature_indices": ACQ_SEMANTIC_GAIN_INDICES,
            "acquisition_graph_gain_feature_indices": ACQ_GRAPH_GAIN_INDICES,
            "acquisition_temporal_gain_feature_indices": ACQ_TEMPORAL_GAIN_INDICES,
            "acquisition_external_semantic_feature_indices": ACQ_EXTERNAL_SEMANTIC_INDICES,
            "trace_aka_feature_indices": ACQ_TRACE_AKA_INDICES,
            "trace_semantic_ag_feature_indices": ACQ_SEMANTIC_AG_INDICES,
            "method_budget_note": (
                "Unified LongMemEval protocol: all test queries are scored against one fixed current-memory graph. "
                "ID queries come from records included in that graph. OOD queries come from withheld records, with "
                "joint/semantic OOD assigned by query support against the current graph. ACA excludes repair-cost "
                "features in this protocol because the repair cache is not tractable for the full unified graph."
            ),
            "embedding_cache": embedding_cache_path,
            "runtime_sec": time.time() - start,
        }
    )
    suffix = (
        f"{args.granularity}_{args.structure_score}_seed{args.seed}_"
        f"mem{str(args.memory_fraction).replace('.', 'p')}_"
        f"close{str(args.close_threshold).replace('.', 'p')}_far{str(args.far_threshold).replace('.', 'p')}_"
        f"crit{args.selection_criterion}"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_prefix = "longmemeval_unified_ood_detection_compare" if args.compare_only else "longmemeval_unified_ood_detection"
    write_csv(OUT_DIR / f"{output_prefix}_results.csv", rows)
    write_csv(OUT_DIR / f"{output_prefix}_results_{suffix}.csv", rows)
    write_csv(OUT_DIR / f"{output_prefix}_operating_results.csv", operating_rows)
    write_csv(OUT_DIR / f"{output_prefix}_operating_results_{suffix}.csv", operating_rows)
    write_text_replace(OUT_DIR / f"{output_prefix}_config.json", json.dumps(config, indent=2))
    write_text_replace(OUT_DIR / f"{output_prefix}_config_{suffix}.json", json.dumps(config, indent=2))
    if not args.compare_only:
        write_csv(OUT_DIR / "longmemeval_unified_ood_detection_uncertainty_results.csv", unc_rows)
        write_csv(OUT_DIR / "longmemeval_unified_ood_detection_incremental_results.csv", inc_rows)
        write_csv(OUT_DIR / "longmemeval_unified_threshold_pilot_results.csv", threshold_pilot_rows)
        write_csv(OUT_DIR / f"longmemeval_unified_threshold_pilot_results_{suffix}.csv", threshold_pilot_rows)
    write_csv(OUT_DIR / f"{output_prefix}_external_choices_{suffix}.csv", external_choice_rows)
    if args.promote:
        if args.compare_only:
            raise ValueError("--promote cannot be used with --compare-only.")
        if args.limit is not None:
            raise ValueError("--promote is only allowed for full-data runs without --limit.")
        TEX_DATA.mkdir(parents=True, exist_ok=True)
        write_csv(TEX_DATA / "longmemeval_unified_ood_detection_results.csv", rows)
        write_csv(TEX_DATA / f"longmemeval_unified_ood_detection_results_{suffix}.csv", rows)
        write_csv(TEX_DATA / "longmemeval_unified_ood_detection_operating_results.csv", operating_rows)
        write_csv(TEX_DATA / f"longmemeval_unified_ood_detection_operating_results_{suffix}.csv", operating_rows)
        write_text_replace(TEX_DATA / "longmemeval_unified_ood_detection_config.json", json.dumps(config, indent=2))
        write_text_replace(TEX_DATA / f"longmemeval_unified_ood_detection_config_{suffix}.json", json.dumps(config, indent=2))
        write_csv(TEX_DATA / "longmemeval_unified_ood_detection_uncertainty_results.csv", unc_rows)
        write_csv(TEX_DATA / "longmemeval_unified_ood_detection_incremental_results.csv", inc_rows)
        write_csv(TEX_DATA / "longmemeval_unified_threshold_pilot_results.csv", threshold_pilot_rows)
        write_csv(TEX_DATA / f"longmemeval_unified_threshold_pilot_results_{suffix}.csv", threshold_pilot_rows)
    print(f"done runtime_sec={config['runtime_sec']:.2f}", flush=True)


if __name__ == "__main__":
    main()
