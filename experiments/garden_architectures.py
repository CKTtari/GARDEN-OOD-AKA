"""Shared typed proposal/support primitives for AF/PF-GARDEN."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Iterable, Mapping

import numpy as np

from garden_protocol import EdgeLayer, GraphView, ProtocolEdge, ReferencePolicy, edge_in_view, reachable_nodes
from garden_query_policy import PredictedPolicy, edge_is_policy_compatible
from garden_relation_verifier import verify_relation


@dataclass(frozen=True)
class ArchitectureResult:
    anchors: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    support_ids: tuple[str, ...]
    candidate_edges: tuple[ProtocolEdge, ...]
    support_edges: tuple[ProtocolEdge, ...]
    requested_policy_families: tuple[str, ...] = ()
    active_policy_families: tuple[str, ...] = ()
    schema_mask_applied: bool = False


@dataclass(frozen=True)
class AcquiredEvidence:
    node_id: str
    text: str
    embedding: np.ndarray
    provenance_id: str
    source_time: str
    insertion_time: str
    fact_key: str | None = None
    fact_value: str | None = None


@dataclass(frozen=True)
class UpdateResult:
    status: str
    node_id: str
    inserted_edges: tuple[ProtocolEdge, ...]
    conflict_ids: tuple[str, ...]
    degree_mode: str
    control_action: str = "continue"


class TypedDualIndex:
    """In-memory reference implementation of the two graph layers.

    The online implementation can replace the vector lookup with the existing
    C++ index; the layer and policy semantics remain unchanged.
    """

    def __init__(
        self,
        node_embeddings: Mapping[str, np.ndarray],
        edges: Iterable[ProtocolEdge],
        node_metadata: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        if not node_embeddings:
            raise ValueError("TypedDualIndex needs at least one node embedding")
        self.node_embeddings = {
            str(node_id): np.asarray(embedding, dtype=np.float32).reshape(-1)
            for node_id, embedding in node_embeddings.items()
        }
        self.node_ids = tuple(sorted(self.node_embeddings))
        self.embeddings = np.vstack([self.node_embeddings[node_id] for node_id in self.node_ids])
        self.node_metadata = {node_id: dict((node_metadata or {}).get(node_id, {})) for node_id in self.node_ids}
        if self.embeddings.ndim != 2 or self.embeddings.shape[1] == 0:
            raise ValueError("Node embeddings must be a non-empty two-dimensional matrix")
        self.edges = tuple(edges)
        self.candidate_edges = tuple(edge for edge in self.edges if edge_in_view(edge, GraphView.ALL_EXTRACTED))
        self.support_edges = tuple(edge for edge in self.edges if edge_in_view(edge, GraphView.VERIFIED_SUPPORT))
        self._policy_cache: dict[
            tuple[object, ...],
            tuple[tuple[ProtocolEdge, ...], dict[str, tuple[str, ...]], dict[str, tuple[ProtocolEdge, ...]]],
        ] = {}
        self._candidate_policy_cache: dict[
            tuple[object, ...],
            tuple[tuple[ProtocolEdge, ...], dict[str, tuple[str, ...]], dict[str, tuple[ProtocolEdge, ...]]],
        ] = {}
        self._proposal_matrix_cache: dict[tuple[str, ...], np.ndarray] = {}
        self._candidate_neighbors: dict[str, set[str]] = {node_id: set() for node_id in self.node_ids}
        for edge in self.candidate_edges:
            self._candidate_neighbors.setdefault(edge.source, set()).add(edge.target)
            self._candidate_neighbors.setdefault(edge.target, set()).add(edge.source)
        self._candidate_edge_map = self._edge_map(self.candidate_edges)
        family_shards: dict[str, set[str]] = {}
        for edge in self.candidate_edges:
            family = edge.resolved_family()
            family_shards.setdefault(family, set()).update((edge.source, edge.target))
        containment_kinds = {
            "article",
            "article_or_link_stub",
            "document",
            "page",
            "paragraph",
            "sentence",
            "session",
            "turn",
        }
        for node_id, metadata in self.node_metadata.items():
            node_kind = str(metadata.get("node_kind", "")).lower()
            if node_kind in containment_kinds:
                family_shards.setdefault("containment", set()).add(node_id)
            if any(metadata.get(field) is not None for field in ("timestamp", "source_time", "session_position")):
                family_shards.setdefault("temporal", set()).add(node_id)
        self._family_shards = {family: frozenset(node_ids) for family, node_ids in family_shards.items()}

    @staticmethod
    def _parse_time(value: str) -> datetime:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))

    def insert_evidence(
        self,
        evidence: AcquiredEvidence,
        connecting_edges: Iterable[ProtocolEdge],
        policy: PredictedPolicy | ReferencePolicy,
        *,
        degree_mode: str = "capped_typed",
        degree_cap: int = 8,
        max_connections: int = 4,
        nli_scores: Mapping[str, float] | None = None,
    ) -> tuple["TypedDualIndex", UpdateResult]:
        """Insert one provenance-preserving node through the shared typed-update path."""
        if degree_mode not in {"none", "total", "capped_typed"}:
            raise ValueError(f"Unsupported degree mode: {degree_mode}")
        if degree_cap <= 0 or max_connections <= 0:
            raise ValueError("degree_cap and max_connections must be positive")
        if evidence.node_id in self.node_embeddings:
            return self, UpdateResult("duplicate", evidence.node_id, (), (), degree_mode, "no_op")
        if self._parse_time(evidence.source_time) > self._parse_time(evidence.insertion_time):
            return self, UpdateResult("invalid_time", evidence.node_id, (), (), degree_mode, "reject")
        normalized_text = " ".join(evidence.text.lower().split())
        for node_id, metadata in self.node_metadata.items():
            existing_text = " ".join(str(metadata.get("text", "")).lower().split())
            if metadata.get("provenance_id") == evidence.provenance_id or (normalized_text and existing_text == normalized_text):
                return self, UpdateResult("duplicate", node_id, (), (), degree_mode, "no_op")

        conflict_ids = tuple(sorted(
            node_id
            for node_id, metadata in self.node_metadata.items()
            if evidence.fact_key
            and metadata.get("fact_key") == evidence.fact_key
            and metadata.get("fact_value") not in {None, evidence.fact_value}
        ))
        new_metadata = {
            "text": evidence.text,
            "provenance_id": evidence.provenance_id,
            "source_time": evidence.source_time,
            "insertion_time": evidence.insertion_time,
            "fact_key": evidence.fact_key,
            "fact_value": evidence.fact_value,
            "state": "unresolved_conflict" if conflict_ids else "active",
        }
        all_metadata = {**self.node_metadata, evidence.node_id: new_metadata}
        nli_scores = nli_scores or {}
        accepted: list[ProtocolEdge] = []
        if not conflict_ids:
            for edge in connecting_edges:
                if evidence.node_id not in {edge.source, edge.target}:
                    continue
                other = edge.target if edge.source == evidence.node_id else edge.source
                if other not in self.node_embeddings or not edge_is_policy_compatible(edge, policy):
                    continue
                decision = verify_relation(edge, all_metadata, nli_score=nli_scores.get(edge.provenance_id))
                if not decision.passed:
                    continue
                family = decision.edge.resolved_family()
                total_degree = sum(1 for existing in self.edges if other in {existing.source, existing.target})
                typed_degree = sum(
                    1
                    for existing in self.edges
                    if other in {existing.source, existing.target} and existing.resolved_family() == family
                )
                if degree_mode == "none":
                    penalty = 1.0
                elif degree_mode == "total":
                    penalty = 1.0 / (1.0 + total_degree)
                else:
                    penalty = 1.0 / (1.0 + min(typed_degree, degree_cap))
                accepted.append(replace(decision.edge, confidence=float(decision.edge.confidence) * penalty))
            accepted = sorted(
                accepted,
                key=lambda edge: (-edge.confidence, edge.source, edge.target, edge.relation),
            )[:max_connections]

        conflict_edges = [
            ProtocolEdge(
                source=evidence.node_id,
                target=node_id,
                relation="contradicts",
                origin="deterministic_rule",
                provenance_id=f"conflict:{evidence.provenance_id}:{node_id}",
                verified=False,
                layer=EdgeLayer.CANDIDATE,
                family="factual",
            )
            for node_id in conflict_ids
        ]
        updated_embeddings = {**self.node_embeddings, evidence.node_id: np.asarray(evidence.embedding, dtype=np.float32)}
        updated = TypedDualIndex(updated_embeddings, (*self.edges, *accepted, *conflict_edges), all_metadata)
        status = "conflict" if conflict_ids else ("inserted" if accepted else "inserted_unconnected")
        action = "abstain_acquire" if conflict_ids else "continue"
        return updated, UpdateResult(status, evidence.node_id, tuple(accepted), conflict_ids, degree_mode, action)

    def vector_proposal(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        node_ids: Iterable[str] | None = None,
    ) -> tuple[str, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query and node embedding dimensions do not match")
        if node_ids is None:
            selected_ids = self.node_ids
            selected_embeddings = self.embeddings
        else:
            selected_ids = tuple(sorted(set(str(node_id) for node_id in node_ids)))
            missing = sorted(set(selected_ids) - set(self.node_embeddings))
            if missing:
                raise ValueError(f"Proposal shard contains unknown nodes: {missing[:5]}")
            if not selected_ids:
                raise ValueError("Vector proposal received an empty relation-family shard")
            selected_embeddings = self._proposal_matrix_cache.get(selected_ids)
            if selected_embeddings is None:
                selected_embeddings = np.vstack([self.node_embeddings[node_id] for node_id in selected_ids])
                self._proposal_matrix_cache[selected_ids] = selected_embeddings
        scores = selected_embeddings @ query
        count = min(top_k, len(selected_ids))
        provisional = np.argpartition(-scores, count - 1)[:count]
        boundary = float(np.min(scores[provisional]))
        strictly_better = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)
        chosen = np.concatenate((strictly_better, tied[: count - len(strictly_better)]))
        # selected_ids is lexicographically sorted, so the numeric index is an
        # exact, allocation-light replacement for the former string tie-break.
        order = np.lexsort((chosen, -scores[chosen]))
        return tuple(selected_ids[index] for index in chosen[order])

    def _policy_edges(self, edges: Iterable[ProtocolEdge], policy: PredictedPolicy | ReferencePolicy) -> tuple[ProtocolEdge, ...]:
        return tuple(edge for edge in edges if edge_is_policy_compatible(edge, policy))

    @staticmethod
    def _policy_key(policy: PredictedPolicy | ReferencePolicy) -> tuple[object, ...]:
        return (
            tuple(policy.allowed_families),
            policy.direction,
            policy.temporal_constraint,
            int(policy.max_hops),
        )

    @staticmethod
    def _edge_map(edges: Iterable[ProtocolEdge]) -> dict[str, tuple[ProtocolEdge, ...]]:
        mapping: dict[str, list[ProtocolEdge]] = {}
        for edge in edges:
            mapping.setdefault(edge.source, []).append(edge)
            mapping.setdefault(edge.target, []).append(edge)
        return {node_id: tuple(values) for node_id, values in mapping.items()}

    def _policy_graph(
        self, policy: PredictedPolicy | ReferencePolicy
    ) -> tuple[tuple[ProtocolEdge, ...], dict[str, tuple[str, ...]], dict[str, tuple[ProtocolEdge, ...]]]:
        key = self._policy_key(policy)
        cached = self._policy_cache.get(key)
        if cached is not None:
            return cached
        edges = self._policy_edges(self.support_edges, policy)
        adjacency: dict[str, set[str]] = {}
        for edge in edges:
            if policy.direction in {"forward", "both"} or edge.direction == "both":
                adjacency.setdefault(edge.source, set()).add(edge.target)
            if policy.direction in {"reverse", "both"} or edge.direction == "both":
                adjacency.setdefault(edge.target, set()).add(edge.source)
        resolved = (
            edges,
            {node_id: tuple(sorted(neighbors)) for node_id, neighbors in adjacency.items()},
            self._edge_map(edges),
        )
        self._policy_cache[key] = resolved
        return resolved

    def _candidate_policy_graph(
        self, policy: PredictedPolicy | ReferencePolicy
    ) -> tuple[tuple[ProtocolEdge, ...], dict[str, tuple[str, ...]], dict[str, tuple[ProtocolEdge, ...]]]:
        key = self._policy_key(policy)
        cached = self._candidate_policy_cache.get(key)
        if cached is not None:
            return cached
        edges = self._policy_edges(self.candidate_edges, policy)
        adjacency: dict[str, set[str]] = {}
        for edge in edges:
            if policy.direction in {"forward", "both"} or edge.direction == "both":
                adjacency.setdefault(edge.source, set()).add(edge.target)
            if policy.direction in {"reverse", "both"} or edge.direction == "both":
                adjacency.setdefault(edge.target, set()).add(edge.source)
        resolved = (
            edges,
            {node_id: tuple(sorted(neighbors)) for node_id, neighbors in adjacency.items()},
            self._edge_map(edges),
        )
        self._candidate_policy_cache[key] = resolved
        return resolved

    @staticmethod
    def _reachable(anchors: tuple[str, ...], adjacency: Mapping[str, tuple[str, ...]], max_hops: int) -> set[str]:
        visited = set(anchors)
        frontier = set(anchors)
        for _ in range(max_hops):
            next_frontier = {neighbor for node_id in frontier for neighbor in adjacency.get(node_id, ())} - visited
            if not next_frontier:
                break
            visited.update(next_frontier)
            frontier = next_frontier
        return visited

    @staticmethod
    def _induced_edges(
        edge_map: Mapping[str, tuple[ProtocolEdge, ...]], node_ids: set[str]
    ) -> tuple[ProtocolEdge, ...]:
        incident = {edge for node_id in node_ids for edge in edge_map.get(node_id, ())}
        return tuple(sorted(
            (edge for edge in incident if edge.source in node_ids and edge.target in node_ids),
            key=lambda edge: (edge.source, edge.target, edge.relation, edge.provenance_id),
        ))

    def run_af(
        self,
        query_embedding: np.ndarray,
        policy: PredictedPolicy | ReferencePolicy,
        top_k: int = 5,
        anchors: tuple[str, ...] | None = None,
    ) -> ArchitectureResult:
        anchors = anchors or self.vector_proposal(query_embedding, top_k)
        candidate_ids = set(anchors)
        for anchor in anchors:
            candidate_ids.update(self._candidate_neighbors.get(anchor, ()))
        support_edges, support_adjacency, support_edge_map = self._policy_graph(policy)
        support_ids = self._reachable(anchors, support_adjacency, int(policy.max_hops))
        return ArchitectureResult(
            anchors=anchors,
            candidate_ids=tuple(sorted(candidate_ids)),
            support_ids=tuple(sorted(support_ids & candidate_ids)),
            candidate_edges=self._induced_edges(self._candidate_edge_map, candidate_ids),
            support_edges=self._induced_edges(support_edge_map, candidate_ids),
            requested_policy_families=tuple(policy.allowed_families),
            active_policy_families=tuple(policy.allowed_families),
        )

    def run_pf(
        self,
        query_embedding: np.ndarray,
        policy: PredictedPolicy | ReferencePolicy,
        top_k: int = 5,
        anchors: tuple[str, ...] | None = None,
    ) -> ArchitectureResult:
        requested_families = tuple(policy.allowed_families)
        available_families = tuple(sorted(family for family, nodes in self._family_shards.items() if nodes))
        active_families = tuple(family for family in requested_families if family in available_families)
        schema_mask_applied = False
        effective_policy = policy
        if not active_families:
            if not available_families:
                raise ValueError("PF-GARDEN memory snapshot contains no non-empty relation-family shard")
            if not isinstance(policy, PredictedPolicy):
                raise ValueError(
                    "PF-GARDEN reference policy has no available relation-family shard; "
                    "the dataset schema mapping must be corrected"
                )
            selected_family = max(
                available_families,
                key=lambda family: (policy.family_probabilities.get(family, 0.0), family),
            )
            active_families = (selected_family,)
            schema_mask_applied = True
            effective_policy = PredictedPolicy(
                allowed_families=active_families,
                direction=policy.direction,
                temporal_constraint=policy.temporal_constraint,
                max_hops=policy.max_hops,
                family_probabilities=policy.family_probabilities,
            )
        candidate_edges, candidate_adjacency, candidate_edge_map = self._candidate_policy_graph(effective_policy)
        shard_nodes = set().union(*(self._family_shards.get(family, ()) for family in active_families))
        if not shard_nodes:
            raise ValueError(
                "PF-GARDEN policy selected no non-empty relation-family shard; "
                "the policy/schema mapping must be corrected before evaluation"
            )
        if anchors is not None and not set(anchors).issubset(shard_nodes):
            raise ValueError("PF-GARDEN received anchors outside the selected relation-family shards")
        anchors = anchors or self.vector_proposal(query_embedding, top_k, node_ids=shard_nodes)
        candidate_ids = set(anchors)
        frontier = set(anchors)
        for _ in range(max(1, int(policy.max_hops))):
            next_frontier = set()
            for node_id in frontier:
                next_frontier.update(candidate_adjacency.get(node_id, ()))
            next_frontier -= candidate_ids
            if not next_frontier:
                break
            candidate_ids.update(next_frontier)
            frontier = next_frontier
        support_edges, support_adjacency, support_edge_map = self._policy_graph(effective_policy)
        support_ids = self._reachable(anchors, support_adjacency, int(effective_policy.max_hops))
        return ArchitectureResult(
            anchors=anchors,
            candidate_ids=tuple(sorted(candidate_ids)),
            support_ids=tuple(sorted(support_ids & candidate_ids)),
            candidate_edges=self._induced_edges(candidate_edge_map, candidate_ids),
            support_edges=self._induced_edges(support_edge_map, candidate_ids),
            requested_policy_families=requested_families,
            active_policy_families=active_families,
            schema_mask_applied=schema_mask_applied,
        )

    def run_a(
        self,
        query_embedding: np.ndarray,
        policy: PredictedPolicy | ReferencePolicy,
        top_k: int = 5,
        anchors: tuple[str, ...] | None = None,
    ) -> ArchitectureResult:
        """Compatibility alias for archived experiment records."""
        return self.run_af(query_embedding, policy, top_k=top_k, anchors=anchors)

    def run_c(
        self,
        query_embedding: np.ndarray,
        policy: PredictedPolicy | ReferencePolicy,
        top_k: int = 5,
        anchors: tuple[str, ...] | None = None,
    ) -> ArchitectureResult:
        """Compatibility alias for archived experiment records."""
        return self.run_pf(query_embedding, policy, top_k=top_k, anchors=anchors)
