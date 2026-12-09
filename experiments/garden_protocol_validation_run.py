"""Validation-only comparison of legacy, AF- and PF-GARDEN on real data."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from garden_architectures import TypedDualIndex
from garden_dataset_adapters import LOADERS, DatasetBundle, load_extension_bundle
from garden_detector_features import (
    COMMON_THREE_INDICES,
    EXTENDED_COMMON_THREE_INDICES,
    EXTENDED_MEMORY_INDICES,
    MEMORY_DICTIONARY_INDICES,
    ROUTED_GRAPH_SOURCE_INDICES,
    SEMANTIC_DICTIONARY_INDICES,
    SEMANTIC_ONLY_INDICES,
    memory_detector_features,
)
from garden_metrics import detection_metrics
from garden_query_policy import (
    SharedQueryToSupportPolicy,
    build_policy_supervision_graph,
    derive_query_policy_supervision,
)

_FULL_SNAPSHOT_CACHE: dict[int, set[str]] = {}
from garden_adaptive_core import adaptive_component_selection, build_garden_detector, garden_score
from longmemeval_ood_detection_run import choose_weights, fit_component_normalizer, normalize_components


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
POLICY_DIR = ROOT / "data" / "processed" / "garden_shared_policy"
POLICY_PROTOCOL_VERSION = "train-path-v2"
_CPP_PARITY_ROWS: dict[tuple[str, str, str], np.ndarray] = {}
_CPP_PARITY_MAX = 0.0
_CPP_PARITY_COUNT = 0
_CPP_PARITY_WORST: tuple[object, ...] = ()


def _select_indices(bundle: DatasetBundle, eligible: set[int], limit: int | None) -> list[int]:
    ordered = sorted(eligible, key=lambda index: bundle.records[index].record_id)
    if limit is None or limit >= len(ordered):
        return ordered
    by_label: dict[str, list[int]] = {}
    for index in ordered:
        by_label.setdefault(bundle.records[index].label.value, []).append(index)
    selected: list[int] = []
    cursors = {label: 0 for label in by_label}
    labels = sorted(by_label)
    while len(selected) < limit:
        progressed = False
        for label in labels:
            cursor = cursors[label]
            if cursor < len(by_label[label]) and len(selected) < limit:
                selected.append(by_label[label][cursor])
                cursors[label] += 1
                progressed = True
        if not progressed:
            break
    return sorted(selected)


def select_indices(bundle: DatasetBundle, limit: int | None) -> list[int]:
    return _select_indices(bundle, set(range(len(bundle.records))), limit)


def select_train_validation_indices(bundle: DatasetBundle, limit: int | None) -> list[int]:
    eligible = set(bundle.metadata["split_indices"]["train"]) | set(bundle.metadata["split_indices"]["validation"])
    return _select_indices(bundle, eligible, limit)


def select_split_indices(bundle: DatasetBundle, split: str, limit: int | None) -> list[int]:
    if split == "train_validation":
        return select_train_validation_indices(bundle, limit)
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split {split!r}")
    return _select_indices(bundle, set(bundle.metadata["split_indices"][split]), limit)


def encode(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    if not texts:
        raise ValueError("Cannot encode an empty text list")
    dimension = int(model.get_sentence_embedding_dimension())
    encoded = np.empty((len(texts), dimension), dtype=np.float32)
    outer_batch = 8192
    encode_started = time.perf_counter()
    for start in range(0, len(texts), outer_batch):
        stop = min(start + outer_batch, len(texts))
        encoded[start:stop] = model.encode(
            texts[start:stop],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if len(texts) > outer_batch:
            print(
                f"    encoded {stop}/{len(texts)} elapsed={time.perf_counter() - encode_started:.1f}s",
                flush=True,
            )
    return encoded


def snapshot_node_ids(bundle: DatasetBundle, record_index: int) -> set[str]:
    record = bundle.records[record_index]
    if bundle.name == "fever":
        # The historical lexical top-50 is retrieval output, not the memory
        # snapshot.  AF must propose from the complete memory and PF must shard
        # that same memory before proposing.
        return _FULL_SNAPSHOT_CACHE.setdefault(id(bundle), set(bundle.metadata["memory_node_ids"]))
    if bundle.metadata.get("memory_node_ids"):
        return set(bundle.metadata["memory_node_ids"])
    if bundle.name == "longmemeval":
        query_id = record.record_id.rsplit("::", 1)[0]
        cutoff_key = "first_evidence_session_position" if record.record_id.endswith("::pre_evidence") else "last_evidence_session_position"
        cutoff = int(record.metadata[cutoff_key])
        inclusive = record.record_id.endswith("::post_evidence")
        return {
            node_id
            for node_id, node in bundle.nodes.items()
            if node_id.startswith(f"{query_id}::")
            and not node.get("evaluation_only", False)
            and (int(node["session_position"]) <= cutoff if inclusive else int(node["session_position"]) < cutoff)
        }
    if bundle.name == "locomo":
        scene_id = str(record.metadata["scene_id"])
        prefix = int(record.metadata["prefix_session"])
        return {
            node_id
            for node_id, node in bundle.nodes.items()
            if node_id.startswith(f"{scene_id}::")
            and not node.get("evaluation_only", False)
            and int(node["session_position"]) <= prefix
        }
    raise ValueError(f"No snapshot resolver for dataset {bundle.name}")


def snapshot_index(
    bundle: DatasetBundle,
    node_embeddings: dict[str, np.ndarray],
    record_index: int,
    cache: dict[object, TypedDualIndex],
) -> TypedDualIndex:
    if bundle.name == "fever":
        key = ("fever-full-memory",)
        if key not in cache:
            snapshot = set(node_embeddings)
            local_edges = [edge for edge in bundle.edges if edge.source in snapshot and edge.target in snapshot]
            cache[key] = TypedDualIndex(
                node_embeddings,
                local_edges,
                {node_id: bundle.nodes[node_id] for node_id in snapshot},
            )
        return cache[key]
    snapshot = snapshot_node_ids(bundle, record_index) & set(node_embeddings)
    if not snapshot:
        raise ValueError(f"Empty snapshot for {bundle.name} record {bundle.records[record_index].record_id}")
    key = tuple(sorted(snapshot))
    if key not in cache:
        local_edges = [edge for edge in bundle.edges if edge.source in snapshot and edge.target in snapshot]
        cache[key] = TypedDualIndex(
            {node_id: node_embeddings[node_id] for node_id in snapshot},
            local_edges,
            {node_id: bundle.nodes[node_id] for node_id in snapshot},
        )
    return cache[key]


def run_dataset(
    bundle: DatasetBundle,
    model: SentenceTransformer,
    shared_policy: SharedQueryToSupportPolicy,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    global _CPP_PARITY_MAX, _CPP_PARITY_COUNT, _CPP_PARITY_WORST
    train_set = set(bundle.metadata["split_indices"]["train"])
    validation_set = set(bundle.metadata["split_indices"]["validation"])
    selected = select_train_validation_indices(bundle, args.limit)
    if bundle.name == "fever":
        needed_node_ids = set(snapshot_node_ids(bundle, selected[0]))
    else:
        needed_node_ids = set()
        for record_index in selected:
            needed_node_ids.update(snapshot_node_ids(bundle, record_index))
    ordered_node_ids = sorted(needed_node_ids)
    print(f"  {bundle.name}: encoding {len(ordered_node_ids)} snapshot nodes and {len(selected)} queries", flush=True)
    node_embeddings_array = encode(
        model,
        [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in ordered_node_ids],
        args.batch_size,
    )
    node_embeddings = {node_id: node_embeddings_array[index] for index, node_id in enumerate(ordered_node_ids)}
    query_embeddings = encode(model, [bundle.records[index].query for index in selected], args.batch_size)
    shared_predictions = shared_policy.predict(query_embeddings)
    rows: list[dict[str, object]] = []
    index_cache: dict[object, TypedDualIndex] = {}
    all_configurations = [
        ("legacy", "fixed", (("semantic-energy", SEMANTIC_ONLY_INDICES), ("semantic-7", SEMANTIC_DICTIONARY_INDICES), ("common-3-lr", COMMON_THREE_INDICES), ("memory-14", MEMORY_DICTIONARY_INDICES))),
        ("af-garden", "fixed", (("common-3-lr", EXTENDED_COMMON_THREE_INDICES), ("memory-14+routed-5", EXTENDED_MEMORY_INDICES))),
        ("af-garden", "shared", (("common-3-lr", EXTENDED_COMMON_THREE_INDICES), ("memory-14+routed-5", EXTENDED_MEMORY_INDICES))),
        ("pf-garden", "fixed", (("common-3-lr", EXTENDED_COMMON_THREE_INDICES), ("memory-14+routed-5", EXTENDED_MEMORY_INDICES))),
        ("pf-garden", "shared", (("common-3-lr", EXTENDED_COMMON_THREE_INDICES), ("memory-14+routed-5", EXTENDED_MEMORY_INDICES))),
    ]
    requested = {item.strip() for item in args.configurations.split(",") if item.strip()}
    known = {f"{architecture}:{policy}" for architecture, policy, _ in all_configurations}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"Unknown configurations {unknown}; choose from {sorted(known)}")
    if "legacy:fixed" not in requested:
        requested.add("legacy:fixed")
    configurations = [
        item for item in all_configurations if f"{item[0]}:{item[1]}" in requested
    ]
    labels = np.asarray([0 if bundle.records[index].label.value == "id" else 1 for index in selected], dtype=np.int64)
    train_positions = [position for position, record_index in enumerate(selected) if record_index in train_set]
    validation_positions = [position for position, record_index in enumerate(selected) if record_index in validation_set]
    train_labels = labels[train_positions]
    validation_labels = labels[validation_positions]
    if len(set(train_labels.tolist())) != 2 or len(set(validation_labels.tolist())) != 2:
        raise ValueError(f"{bundle.name} train/validation must both contain ID and OOD")
    legacy_features: dict[int, np.ndarray] = {}
    global_anchor_cache: dict[int, tuple[str, ...]] = {}
    routed_feature_cache: dict[tuple[object, ...], tuple[np.ndarray, dict[str, object]]] = {}
    for architecture, policy_mode, feature_sets in configurations:
        run_name = f"{architecture}-{policy_mode}"
        print(f"    {bundle.name} {run_name}: 0/{len(selected)}", flush=True)
        features: list[np.ndarray] = []
        schema_mask_count = 0
        progress_every = max(1, min(500, len(selected) // 20))
        stage_started = time.perf_counter()
        for position, record_index in enumerate(selected):
            record = bundle.records[record_index]
            policy = record.reference_policy if policy_mode == "fixed" else shared_predictions[position]
            index = snapshot_index(bundle, node_embeddings, record_index, index_cache)
            policy_key = (
                tuple(policy.allowed_families),
                policy.direction,
                policy.temporal_constraint,
                int(policy.max_hops),
            )
            feature_key = (position, architecture, policy_key)
            cached_feature = routed_feature_cache.get(feature_key)
            if cached_feature is None:
                global_anchors = None
                if architecture in {"legacy", "af-garden"}:
                    global_anchors = global_anchor_cache.get(position)
                    if global_anchors is None:
                        global_anchors = index.vector_proposal(query_embeddings[position], args.top_k)
                        global_anchor_cache[position] = global_anchors
                cached_feature = memory_detector_features(
                    index,
                    query_embeddings[position],
                    record.query,
                    record.metadata.get("question_timestamp"),
                    policy,
                    architecture,
                    top_k=args.top_k,
                    radius=args.radius,
                    temperature=args.temperature,
                    global_anchors=global_anchors,
                )
                routed_feature_cache[feature_key] = cached_feature
            feature, diagnostics = cached_feature
            schema_mask_count += int(bool(diagnostics.get("schema_mask_applied", False)))
            if architecture == "legacy":
                legacy_features[position] = feature
            else:
                if position not in legacy_features:
                    raise RuntimeError("Legacy detector features must be computed before routed features")
                feature = np.concatenate([legacy_features[position], feature[list(ROUTED_GRAPH_SOURCE_INDICES)]])
            if _CPP_PARITY_ROWS:
                expected = _CPP_PARITY_ROWS.get((record.record_id, architecture, policy_mode))
                if expected is None:
                    raise ValueError(f"C++ parity output missing {record.record_id}/{architecture}/{policy_mode}")
                width = len(feature)
                deltas = np.abs(np.asarray(feature, dtype=np.float32) - expected[:width])
                difference = float(np.max(deltas))
                if difference > _CPP_PARITY_MAX:
                    feature_index = int(np.argmax(deltas))
                    _CPP_PARITY_MAX = difference
                    _CPP_PARITY_WORST = (
                        record.record_id, architecture, policy_mode, feature_index,
                        float(feature[feature_index]), float(expected[feature_index]),
                    )
                _CPP_PARITY_COUNT += 1
            features.append(feature)
            if (position + 1) % progress_every == 0 or position + 1 == len(selected):
                print(
                    f"    {bundle.name} {run_name}: {position + 1}/{len(selected)} "
                    f"elapsed={time.perf_counter() - stage_started:.1f}s",
                    flush=True,
                )
        feature_matrix = np.vstack(features)
        for feature_set, indices in feature_sets:
            scaler = StandardScaler()
            train_features = scaler.fit_transform(feature_matrix[train_positions][:, indices])
            validation_features = scaler.transform(feature_matrix[validation_positions][:, indices])
            calibrator = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=0,
            ).fit(train_features, train_labels)
            validation_scores = calibrator.predict_proba(validation_features)[:, 1]
            metrics = detection_metrics(validation_labels, validation_scores)
            rows.append(
                {
                    "dataset": bundle.name,
                    "architecture": architecture,
                    "policy": policy_mode,
                    "feature_set": feature_set,
                    "split": "validation",
                    "n": len(validation_labels),
                    "train_n": len(train_labels),
                    "label_counts": json.dumps(dict(Counter("id" if label == 0 else "ood" for label in validation_labels)), sort_keys=True),
                    "weights": "",
                    "selection": "",
                    "schema_mask_count": schema_mask_count,
                    **metrics,
                }
            )
        weighted_indices = COMMON_THREE_INDICES if architecture == "legacy" else EXTENDED_COMMON_THREE_INDICES
        normalizer = fit_component_normalizer(feature_matrix[train_positions][:, weighted_indices])
        train_components = normalize_components(feature_matrix[train_positions][:, weighted_indices], normalizer)
        validation_components = normalize_components(feature_matrix[validation_positions][:, weighted_indices], normalizer)
        weights = choose_weights(train_labels, train_components)
        weighted_scores = validation_components @ np.asarray(weights, dtype=np.float32)
        weighted_probabilities = 1.0 / (1.0 + np.exp(-np.clip(weighted_scores, -30.0, 30.0)))
        rows.append(
            {
                "dataset": bundle.name,
                "architecture": architecture,
                "policy": policy_mode,
                "feature_set": "garden-weighted-3",
                "split": "validation",
                "n": len(validation_labels),
                "train_n": len(train_labels),
                "label_counts": json.dumps(dict(Counter("id" if label == 0 else "ood" for label in validation_labels)), sort_keys=True),
                "weights": json.dumps([float(value) for value in weights]),
                "selection": "",
                "schema_mask_count": schema_mask_count,
                **detection_metrics(validation_labels, weighted_probabilities),
            }
        )
        if architecture == "legacy":
            components = {
                "semantic": list(SEMANTIC_DICTIONARY_INDICES),
                "neighbor": [1, 2, 7],
                "structure": [3, 12],
                "temporal": [10, 11],
            }
        else:
            components = {
                "semantic": list(SEMANTIC_DICTIONARY_INDICES),
                "neighbor": [1, 2, 7],
                "structure": [3, 12],
                "temporal": [10, 11],
                "routed_neighbor": [14, 15, 17],
                "routed_structure": [16, 18],
            }
        train_types = [bundle.records[selected[position]].label.value for position in train_positions]
        selected_names, selected_indices, cv_score, _ = adaptive_component_selection(
            feature_matrix[train_positions],
            train_labels,
            train_types,
            components,
            base="semantic",
            criterion="overall",
            use_cv=True,
            n_splits=3,
        )
        aca_model = build_garden_detector(feature_matrix[train_positions], train_labels, selected_indices)
        aca_scores = garden_score(aca_model, feature_matrix[validation_positions], selected_indices)
        rows.append(
            {
                "dataset": bundle.name,
                "architecture": architecture,
                "policy": policy_mode,
                "feature_set": "garden-aca",
                "split": "validation",
                "n": len(validation_labels),
                "train_n": len(train_labels),
                "label_counts": json.dumps(dict(Counter("id" if label == 0 else "ood" for label in validation_labels)), sort_keys=True),
                "weights": "",
                "selection": json.dumps({"components": selected_names, "indices": selected_indices, "train_cv_auroc": cv_score}, sort_keys=True),
                "schema_mask_count": schema_mask_count,
                **detection_metrics(validation_labels, aca_scores),
            }
        )
    return rows


def shared_policy_checkpoint(args: argparse.Namespace) -> Path:
    model_tag = "".join(character if character.isalnum() else "-" for character in args.model).strip("-")
    memory_tag = str(args.memory_fraction).replace(".", "p")
    threshold_tag = str(args.family_threshold).replace(".", "p")
    return POLICY_DIR / (
        f"shared_query_policy_{POLICY_PROTOCOL_VERSION}_{model_tag}_seed{args.seed}_"
        f"mem{memory_tag}_threshold{threshold_tag}.pkl"
    )


def load_or_train_shared_policy(
    model: SentenceTransformer,
    args: argparse.Namespace,
) -> tuple[SharedQueryToSupportPolicy, dict[str, object]]:
    checkpoint = shared_policy_checkpoint(args)
    if checkpoint.exists():
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("protocol_version") != POLICY_PROTOCOL_VERSION:
            raise ValueError(f"Shared policy checkpoint has wrong protocol version: {checkpoint}")
        print(f"loading frozen cross-dataset policy: {checkpoint}", flush=True)
        return payload["policy"], payload["metadata"]

    query_texts: list[str] = []
    reference_policies = []
    supervision_counts: Counter[str] = Counter()
    train_counts: dict[str, int] = {}
    for name in sorted(LOADERS):
        bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
        train_indices = list(bundle.metadata["split_indices"]["train"])
        supervision_graph = build_policy_supervision_graph(bundle.edges)
        for index in train_indices:
            record = bundle.records[index]
            supervision = derive_query_policy_supervision(record, supervision_graph)
            query_texts.append(record.query)
            reference_policies.append(supervision.policy)
            supervision_counts[supervision.source] += 1
        train_counts[name] = len(train_indices)
        print(f"  shared policy supervision {name}: {len(train_indices)} train queries", flush=True)

    embeddings = encode(model, query_texts, args.batch_size)
    policy = SharedQueryToSupportPolicy(family_threshold=args.family_threshold).fit(
        embeddings,
        reference_policies,
    )
    metadata = {
        "protocol_version": POLICY_PROTOCOL_VERSION,
        "datasets": sorted(LOADERS),
        "train_counts": train_counts,
        "supervision_counts": dict(supervision_counts),
        "model": args.model,
        "seed": args.seed,
        "memory_fraction": args.memory_fraction,
        "family_threshold": args.family_threshold,
        "validation_or_test_supervision": False,
    }
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("wb") as handle:
        pickle.dump({"protocol_version": POLICY_PROTOCOL_VERSION, "policy": policy, "metadata": metadata}, handle)
    print(f"wrote frozen cross-dataset policy: {checkpoint}", flush=True)
    return policy, metadata


def run(args: argparse.Namespace) -> None:
    global _CPP_PARITY_ROWS, _CPP_PARITY_MAX, _CPP_PARITY_COUNT, _CPP_PARITY_WORST
    start = time.time()
    model = SentenceTransformer(args.model, local_files_only=True)
    rows: list[dict[str, object]] = []
    _CPP_PARITY_ROWS = {}
    _CPP_PARITY_MAX = 0.0
    _CPP_PARITY_COUNT = 0
    _CPP_PARITY_WORST = ()
    if args.parity_cpp_csv:
        with Path(args.parity_cpp_csv).open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                _CPP_PARITY_ROWS[(row["query_id"], row["architecture"], row["policy"])] = np.asarray(
                    [float(row[f"f{index}"]) for index in range(19)], dtype=np.float32
                )
    datasets = sorted(LOADERS) if args.dataset == "all" else [args.dataset]
    shared_policy, policy_metadata = load_or_train_shared_policy(model, args)
    if args.train_policy_only:
        print(json.dumps(policy_metadata, indent=2), flush=True)
        return
    dataset_protocols: dict[str, dict[str, object]] = {}
    for name in datasets:
        bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
        dataset_protocols[name] = {
            key: bundle.metadata[key]
            for key in ("memory_page_budget", "memory_doc_ids", "memory_fraction", "split_source")
            if key in bundle.metadata
        }
        rows.extend(run_dataset(bundle, model, shared_policy, args))
    if _CPP_PARITY_ROWS:
        print(f"C++ feature parity rows={_CPP_PARITY_COUNT} max_abs_diff={_CPP_PARITY_MAX:.8g} worst={_CPP_PARITY_WORST}", flush=True)
        if _CPP_PARITY_MAX > args.parity_tolerance:
            raise ValueError(f"C++ feature parity exceeded tolerance {args.parity_tolerance}: {_CPP_PARITY_MAX}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / f"garden_protocol_calibrated_validation_results_{args.dataset}_limit{args.limit or 'full'}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {
        **vars(args),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "rows": len(rows),
        "execution_backend": "python_reference_parity_only",
        "policy_checkpoint": str(shared_policy_checkpoint(args).relative_to(ROOT)),
        "policy_training_datasets": policy_metadata["datasets"],
        "policy_train_counts": policy_metadata["train_counts"],
        "policy_supervision_counts": policy_metadata["supervision_counts"],
        "dataset_protocols": dataset_protocols,
        "runtime_seconds": time.time() - start,
        "note": "Validation-only real-data comparison using train-only query-level policy supervision.",
    }
    (OUT_DIR / f"garden_protocol_calibrated_validation_config_{args.dataset}_limit{args.limit or 'full'}.json").write_text(
        json.dumps({**config, "calibrator": "StandardScaler + balanced LogisticRegression fitted on train split"}, indent=2), encoding="utf-8"
    )
    print(f"wrote {output} rows={len(rows)} runtime_seconds={time.time() - start:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", *sorted(LOADERS)], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--family-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--train-policy-only", action="store_true")
    parser.add_argument(
        "--configurations",
        default="legacy:fixed,af-garden:fixed,af-garden:shared,pf-garden:fixed,pf-garden:shared",
        help="Comma-separated feature paths; legacy:fixed is always included because routed detectors reuse its 14 features.",
    )
    parser.add_argument("--parity-cpp-csv", default="")
    parser.add_argument("--parity-tolerance", type=float, default=2e-4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
