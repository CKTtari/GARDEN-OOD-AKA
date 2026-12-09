"""Export the approved protocol to the unified C++ AF/PF feature runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import replace

import numpy as np
from sentence_transformers import SentenceTransformer

from garden_dataset_adapters import LOADERS, DatasetBundle, load_extension_bundle
from garden_protocol import COMMON_RELATION_FAMILIES, EdgeLayer, GraphView, edge_in_view, normalize_relation
from garden_protocol_validation_run import (
    POLICY_PROTOCOL_VERSION,
    encode,
    select_train_validation_indices,
    select_split_indices,
    shared_policy_checkpoint,
    snapshot_node_ids,
)
from garden_query_policy import AdaptedQueryToSupportPolicy
from longmemeval_ood_detection_run import content_tokens


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "src" / "cpp" / "garden_feature_runtime.cpp"
CPP_EXE = CPP_SOURCE.with_suffix(".exe")
OUT_DIR = ROOT / "results" / "cpp-features"
FAMILY_INDEX = {family: index for index, family in enumerate(COMMON_RELATION_FAMILIES)}


def _write_string(handle, value: object) -> None:
    payload = str(value).encode("utf-8")
    handle.write(struct.pack("<I", len(payload)))
    handle.write(payload)


def _timestamp(value: object) -> float:
    if value is None or value == "":
        return math.nan
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp() / 86400.0


def _policy_payload(policy) -> tuple[int, int, int, int, tuple[float, ...]]:
    family_mask = sum(1 << FAMILY_INDEX[family] for family in policy.allowed_families)
    direction = {"forward": 0, "reverse": 1, "both": 2}[policy.direction]
    temporal = {"none": 0, "past_only": 1, "future_only": 2}[policy.temporal_constraint]
    probability_map = getattr(policy, "family_probabilities", None)
    allowed = set(policy.allowed_families)
    probabilities = tuple(
        float(probability_map.get(family, 0.0)) if probability_map else float(family in allowed)
        for family in COMMON_RELATION_FAMILIES
    )
    return family_mask, direction, temporal, int(policy.max_hops), probabilities


def _node_shard_mask(metadata: dict[str, object]) -> int:
    mask = 0
    kind = str(metadata.get("node_kind", "")).lower()
    if kind in {"article", "article_or_link_stub", "document", "page", "paragraph", "sentence", "session", "turn"}:
        mask |= 1 << FAMILY_INDEX["containment"]
    if kind in {"evidence_source", "fact_claim"}:
        # MultiFC releases ranked web sources rather than a claim-source graph;
        # expose the source's factual shard without inventing support edges.
        mask |= 1 << FAMILY_INDEX["factual"]
    if any(metadata.get(field) is not None for field in ("timestamp", "source_time", "session_position")):
        mask |= 1 << FAMILY_INDEX["temporal"]
    return mask


def _temporal_orientation(relation: str) -> int:
    normalized = normalize_relation(relation)
    if normalized in {"after", "temporal_next", "session_next", "turn_next"}:
        return 1
    if normalized in {"before", "temporal_prev", "session_prev", "turn_prev"}:
        return -1
    return 0


def compile_runtime() -> None:
    if not CPP_SOURCE.exists():
        raise FileNotFoundError(f"Missing C++ feature source: {CPP_SOURCE}")
    if CPP_EXE.exists() and CPP_EXE.stat().st_mtime >= CPP_SOURCE.stat().st_mtime:
        return
    command = ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", str(CPP_SOURCE), "-o", str(CPP_EXE)]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"C++ compile failed\n{completed.stdout}\n{completed.stderr}")


def _artifact_suffix(args: argparse.Namespace) -> str:
    suffix = "_shared-adapter" if args.schema_adapter else ""
    if args.output_tag:
        suffix += f"_{args.output_tag}"
    if args.graph_view != GraphView.VERIFIED_SUPPORT.value:
        suffix += f"_graph-{args.graph_view}"
    if args.split != "train_validation":
        suffix += f"_split-{args.split}"
    if args.edge_drop_rate or args.edge_family_error_rate:
        # Keep perturbation parameters before the detector-version suffix so
        # downstream loaders can append `_reliability-features` uniformly.
        suffix += f"_noise-drop{args.edge_drop_rate:.2f}-family{args.edge_family_error_rate:.2f}"
    if args.reliability_features:
        suffix += "_reliability-features"
    return suffix


def export_workload(bundle: DatasetBundle, model: SentenceTransformer, shared_policy, args: argparse.Namespace) -> tuple[Path, dict[str, object]]:
    if args.split == "train_validation":
        selected = select_train_validation_indices(bundle, args.limit)
    elif args.split == "train_test":
        selected = select_split_indices(bundle, "train", args.limit) + select_split_indices(bundle, "test", args.limit)
    else:
        selected = select_split_indices(bundle, args.split, args.limit)
    if not selected:
        raise ValueError(f"Requested split {args.split!r} has no records for {bundle.name}")
    if bundle.metadata.get("memory_node_ids"):
        shared_snapshot = tuple(sorted(snapshot_node_ids(bundle, selected[0])))
        snapshots = [shared_snapshot] * len(selected)
    else:
        snapshots = [tuple(sorted(snapshot_node_ids(bundle, index))) for index in selected]
    unique_snapshots = sorted(set(snapshots))
    all_node_ids = sorted({node_id for snapshot in unique_snapshots for node_id in snapshot})
    print(f"  {bundle.name}: encode {len(all_node_ids)} nodes and {len(selected)} train/validation queries", flush=True)
    node_matrix = encode(model, [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in all_node_ids], args.batch_size)
    node_embedding = {node_id: node_matrix[position] for position, node_id in enumerate(all_node_ids)}
    query_matrix = encode(model, [bundle.records[index].query for index in selected], args.batch_size)
    shared_predictions = shared_policy.predict(query_matrix)

    token_ids: dict[str, int] = {}
    def ids_for(text: str) -> tuple[int, ...]:
        result = []
        for token in sorted(content_tokens(text)):
            if token not in token_ids:
                token_ids[token] = len(token_ids)
            result.append(token_ids[token])
        return tuple(result)

    graph_index = {snapshot: index for index, snapshot in enumerate(unique_snapshots)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workload = OUT_DIR / f"garden_features_{bundle.name}_seed{args.seed}{_artifact_suffix(args)}.bin"
    with workload.open("wb") as handle:
        handle.write(b"GDFE0002")
        handle.write(struct.pack("<III", node_matrix.shape[1], len(unique_snapshots), len(selected)))
        for snapshot in unique_snapshots:
            local = {node_id: position for position, node_id in enumerate(snapshot)}
            graph_view = GraphView(args.graph_view)
            local_edges = [
                edge for edge in bundle.edges
                if not edge.evaluation_only
                and edge.source in local
                and edge.target in local
                and (
                    graph_view != GraphView.METADATA_ONLY
                    or edge_in_view(edge, GraphView.METADATA_ONLY)
                )
            ]
            if args.edge_drop_rate or args.edge_family_error_rate:
                noisy_edges=[]
                families=tuple(COMMON_RELATION_FAMILIES)
                for edge in local_edges:
                    digest=int.from_bytes(hashlib.blake2b(f"{args.seed}:{edge.provenance_id}".encode(),digest_size=8).digest(),"little")
                    unit=(digest % 1000000)/1000000.0
                    if unit < args.edge_drop_rate: continue
                    if unit < args.edge_drop_rate + args.edge_family_error_rate:
                        next_family=families[(FAMILY_INDEX[edge.resolved_family()]+1)%len(families)]
                        edge=replace(edge,family=next_family)
                    noisy_edges.append(edge)
                local_edges=noisy_edges
            _write_string(handle, f"{bundle.name}::{graph_index[snapshot]}")
            handle.write(struct.pack("<II", len(snapshot), len(local_edges)))
            for node_id in snapshot:
                metadata = bundle.nodes[node_id]
                handle.write(np.asarray(node_embedding[node_id], dtype="<f4").tobytes())
                handle.write(struct.pack("<dI", _timestamp(metadata.get("timestamp", metadata.get("source_time"))), _node_shard_mask(metadata)))
                tokens = ids_for(str(metadata.get("text", metadata.get("title", ""))))
                handle.write(struct.pack("<I", len(tokens)))
                if tokens:
                    handle.write(struct.pack(f"<{len(tokens)}I", *tokens))
            for edge in local_edges:
                handle.write(struct.pack(
                    "<IIBBBbfB",
                    local[edge.source], local[edge.target], FAMILY_INDEX[edge.resolved_family()],
                    int(
                        graph_view == GraphView.ALL_EXTRACTED
                        or edge.resolved_layer() == EdgeLayer.SUPPORT
                    ),
                    {"forward": 0, "reverse": 1, "both": 2}[edge.direction],
                    _temporal_orientation(edge.relation),
                    float(edge.confidence),
                    int(normalize_relation(edge.relation) in {"contradicts", "conflict"}),
                ))
        for position, record_index in enumerate(selected):
            record = bundle.records[record_index]
            _write_string(handle, record.record_id)
            label = {"id": 0, "coverage_ood": 1, "structural_ood": 2}[record.label.value]
            handle.write(struct.pack("<Ii", graph_index[snapshots[position]], label))
            handle.write(np.asarray(query_matrix[position], dtype="<f4").tobytes())
            handle.write(struct.pack("<d", _timestamp(record.metadata.get("question_timestamp"))))
            tokens = ids_for(record.query)
            handle.write(struct.pack("<I", len(tokens)))
            if tokens:
                handle.write(struct.pack(f"<{len(tokens)}I", *tokens))
            for policy in (record.reference_policy, shared_predictions[position]):
                family_mask, direction, temporal, max_hops, probabilities = _policy_payload(policy)
                handle.write(struct.pack("<IBBB", family_mask, direction, temporal, max_hops))
                handle.write(struct.pack(f"<{len(probabilities)}f", *probabilities))
    return workload, {
        "dataset": bundle.name,
        "split": args.split,
        "queries": len(selected),
        "graphs": len(unique_snapshots),
        "nodes": len(all_node_ids),
        "tokens": len(token_ids),
    }


def run(args: argparse.Namespace) -> None:
    if not 0.0 <= args.edge_drop_rate <= 1.0 or not 0.0 <= args.edge_family_error_rate <= 1.0 or args.edge_drop_rate + args.edge_family_error_rate > 1.0:
        raise ValueError("edge noise rates must be non-negative and sum to at most one")
    if not args.reliability_features:
        raise ValueError("The feature runtime requires --reliability-features")
    checkpoint = shared_policy_checkpoint(args)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Train the frozen cross-dataset policy first: {checkpoint}")
    workload_args = args
    if args.reuse_workload and args.output_tag:
        workload_args = argparse.Namespace(**vars(args))
        workload_args.output_tag = ""
    workload = OUT_DIR / f"garden_features_{args.dataset}_seed{args.seed}{_artifact_suffix(workload_args)}.bin"
    adapter_checkpoint = checkpoint.with_name(checkpoint.stem + "_schema-adapters.pkl")
    if args.reuse_workload:
        if not workload.exists():
            raise FileNotFoundError(f"Requested existing C++ workload does not exist: {workload}")
        metadata = {"dataset": args.dataset, "split": args.split, "reused_workload": True}
    else:
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("protocol_version") != POLICY_PROTOCOL_VERSION:
            raise ValueError(f"Wrong policy checkpoint protocol: {checkpoint}")
        shared_policy = payload["policy"]
        if args.schema_adapter:
            if not adapter_checkpoint.exists():
                raise FileNotFoundError(f"Missing schema adapter checkpoint: {adapter_checkpoint}")
            with adapter_checkpoint.open("rb") as handle:
                adapter_payload = pickle.load(handle)
            if args.dataset not in adapter_payload["adapters"]:
                raise ValueError(f"Schema adapter checkpoint has no adapter for {args.dataset}")
            shared_policy = AdaptedQueryToSupportPolicy(shared_policy, adapter_payload["adapters"][args.dataset])
        model = SentenceTransformer(args.model, local_files_only=True)
        bundle = load_extension_bundle(args.dataset, seed=args.seed, memory_fraction=args.memory_fraction)
        workload, metadata = export_workload(bundle, model, shared_policy, args)
    compile_runtime()
    output = OUT_DIR / f"garden_features_{args.dataset}_seed{args.seed}{_artifact_suffix(args)}.csv"
    command = [str(CPP_EXE), "--input", str(workload), "--output", str(output), "--top-k", str(args.top_k), "--radius", str(args.radius), "--temperature", str(args.temperature), "--threads", str(args.threads)]
    completed = subprocess.run(command, cwd=ROOT, text=True)
    if completed.returncode:
        raise RuntimeError(f"C++ feature runtime failed with exit code {completed.returncode}")
    config = OUT_DIR / f"garden_features_{args.dataset}_seed{args.seed}{_artifact_suffix(args)}.json"
    config.write_text(json.dumps({
        **metadata,
        **vars(args),
        "backend": "cpp_exact_reused_14_plus_5",
        "feature_cache_version": "legacy14+routed5+reliability14-v2",
        "evaluation_only_edges_exported": False,
        "proposal_cache": "one full-memory score vector per query; reused by legacy/AF and masked for PF shards",
        "policy_checkpoint": str(checkpoint.relative_to(ROOT)),
        "schema_adapter_checkpoint": str(adapter_checkpoint.relative_to(ROOT)) if args.schema_adapter else None,
        "workload": str(workload.relative_to(ROOT)),
        "output": str(output.relative_to(ROOT)),
    }, indent=2), encoding="utf-8")
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--family-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--split", choices=["train_validation", "train_test", "train", "validation", "test"], default="train_validation")
    parser.add_argument("--edge-drop-rate", type=float, default=0.0)
    parser.add_argument("--edge-family-error-rate", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--reuse-workload", action="store_true")
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--schema-adapter", action="store_true")
    parser.add_argument(
        "--graph-view",
        choices=[view.value for view in GraphView],
        default=GraphView.VERIFIED_SUPPORT.value,
    )
    parser.add_argument("--reliability-features", action="store_true")
    run(parser.parse_args())
