"""Route AF/PF graphs through the GARDEN detector feature pipeline."""

from __future__ import annotations

from typing import Iterable

import networkx as nx
import numpy as np

from garden_architectures import TypedDualIndex
from garden_protocol import ProtocolEdge, ReferencePolicy
from garden_query_policy import PredictedPolicy
from longmemeval_ood_detection_run import graph_neighbor_embeddings, retrieval_features


FEATURE_NAMES = (
    "semantic_energy",
    "neighbor_energy",
    "neighbor_softmax",
    "typed_local_absence",
    "max_similarity",
    "topk_similarity_mean",
    "topk_similarity_std",
    "max_neighbor_similarity",
    "max_token_coverage",
    "topk_token_coverage",
    "min_date_gap_log1p",
    "mean_date_gap_log1p",
    "top_edge_density",
    "top_similarity_01_mean",
)
SEMANTIC_ONLY_INDICES = (0,)
SEMANTIC_DICTIONARY_INDICES = (0, 4, 5, 6, 8, 9, 13)
COMMON_THREE_INDICES = (0, 3, 1)
MEMORY_DICTIONARY_INDICES = tuple(range(len(FEATURE_NAMES)))
ROUTED_GRAPH_SOURCE_INDICES = (1, 2, 3, 7, 12)
EXTENDED_MEMORY_INDICES = tuple(range(len(FEATURE_NAMES) + len(ROUTED_GRAPH_SOURCE_INDICES)))
EXTENDED_COMMON_THREE_INDICES = (0, 16, 14)


def _historical_graph_record(
    index: TypedDualIndex,
    node_ids: tuple[str, ...],
    edges: Iterable[ProtocolEdge],
) -> tuple[dict[str, object], np.ndarray, dict[str, int]]:
    """Convert representation shape while leaving feature computation unchanged."""
    node_to_position = {node_id: position for position, node_id in enumerate(node_ids)}
    nodes = []
    for position, node_id in enumerate(node_ids):
        metadata = index.node_metadata[node_id]
        nodes.append(
            {
                **metadata,
                "node_id": node_id,
                "text": str(metadata.get("text", metadata.get("title", ""))),
                "timestamp": metadata.get("timestamp", metadata.get("source_time")),
                "position": metadata.get("position", position),
            }
        )
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(nodes)))
    for edge in edges:
        if edge.source not in node_to_position or edge.target not in node_to_position:
            continue
        source = node_to_position[edge.source]
        target = node_to_position[edge.target]
        graph.add_edge(source, target, rel=edge.relation, weight=float(edge.confidence))
        if edge.direction == "both":
            graph.add_edge(target, source, rel=edge.relation, weight=float(edge.confidence))
    if node_ids == index.node_ids:
        embeddings = index.embeddings
    else:
        embeddings = np.vstack([index.node_embeddings[node_id] for node_id in node_ids]).astype(np.float32, copy=False)
    return {"question_id": "protocol-query", "nodes": nodes, "graph": graph}, embeddings, node_to_position


def memory_detector_features(
    index: TypedDualIndex,
    query_embedding: np.ndarray,
    query_text: str,
    query_timestamp: object,
    policy: PredictedPolicy | ReferencePolicy,
    architecture: str,
    *,
    top_k: int = 5,
    radius: int = 6,
    temperature: float = 0.07,
    global_anchors: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Call the old formal 14-feature implementation on a selected graph."""
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    key = architecture.lower()
    if key == "legacy":
        global_anchors = global_anchors or index.vector_proposal(query, top_k)
        candidate_ids = index.node_ids
        graph_edges = index.candidate_edges
        routed_anchors = global_anchors
        diagnostics = {"schema_mask_applied": False}
    elif key in {"af", "af-garden"}:
        global_anchors = global_anchors or index.vector_proposal(query, top_k)
        result = index.run_af(query, policy, top_k=top_k, anchors=global_anchors)
        candidate_ids = result.candidate_ids
        graph_edges = result.support_edges
        routed_anchors = result.anchors
        diagnostics = {"schema_mask_applied": False}
    elif key in {"pf", "pf-garden"}:
        result = index.run_pf(query, policy, top_k=top_k)
        candidate_ids = result.candidate_ids
        graph_edges = result.support_edges
        routed_anchors = result.anchors
        diagnostics = {
            "schema_mask_applied": result.schema_mask_applied,
            "requested_policy_families": result.requested_policy_families,
            "active_policy_families": result.active_policy_families,
        }
    else:
        raise ValueError(f"Unknown GARDEN architecture: {architecture}")
    if not candidate_ids:
        raise ValueError(f"{architecture} produced no memory candidates")

    if key == "legacy":
        cached = getattr(index, "_legacy_detector_cache", None)
        if cached is None:
            graph_record, node_embeddings, node_to_position = _historical_graph_record(index, candidate_ids, graph_edges)
            neighbor_embeddings = graph_neighbor_embeddings(graph_record, node_embeddings)
            cached = (graph_record, node_embeddings, node_to_position, neighbor_embeddings)
            index._legacy_detector_cache = cached
        graph_record, node_embeddings, node_to_position, neighbor_embeddings = cached
    else:
        graph_record, node_embeddings, node_to_position = _historical_graph_record(index, candidate_ids, graph_edges)
        neighbor_embeddings = graph_neighbor_embeddings(graph_record, node_embeddings)
    anchor_positions = [node_to_position[node_id] for node_id in routed_anchors]
    features = retrieval_features(
        {"question": query_text, "question_timestamp": query_timestamp},
        graph_record,
        query,
        node_embeddings,
        neighbor_embeddings,
        anchor_positions,
        temperature,
        "local_absence",
        radius,
        top_k,
    )
    return features, diagnostics
