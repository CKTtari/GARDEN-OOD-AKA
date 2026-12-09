"""Shared query-conditioned relation policy for AF/PF-GARDEN."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from garden_protocol import (
    COMMON_RELATION_FAMILIES,
    EdgeLayer,
    ProtocolEdge,
    ProtocolQuery,
    ReferencePolicy,
    normalize_relation,
)


@dataclass(frozen=True)
class PredictedPolicy:
    allowed_families: tuple[str, ...]
    direction: str
    temporal_constraint: str
    max_hops: int
    family_probabilities: dict[str, float]


@dataclass(frozen=True)
class PolicySupervision:
    policy: ReferencePolicy
    source: str
    shortest_path_count: int


@dataclass(frozen=True)
class PolicySupervisionGraph:
    adjacency: dict[str, tuple[tuple[str, ProtocolEdge, bool], ...]]


def build_policy_supervision_graph(edges: Iterable[ProtocolEdge]) -> PolicySupervisionGraph:
    adjacency: dict[str, list[tuple[str, ProtocolEdge, bool]]] = defaultdict(list)
    for edge in edges:
        if edge.evaluation_only or edge.resolved_layer() != EdgeLayer.SUPPORT:
            continue
        adjacency[edge.source].append((edge.target, edge, True))
        adjacency[edge.target].append((edge.source, edge, False))
    return PolicySupervisionGraph(
        {node_id: tuple(neighbors) for node_id, neighbors in adjacency.items()}
    )


def derive_query_policy_supervision(
    record: ProtocolQuery,
    edges: Iterable[ProtocolEdge] | PolicySupervisionGraph,
) -> PolicySupervision:
    """Derive train-only policy targets from all equal shortest gold paths.

    Single-evidence records and records without an explicit support path use
    the adapter's provenance-tagged field policy, as approved by the protocol.
    """
    gold = tuple(dict.fromkeys(record.gold_evidence_ids))
    if len(gold) < 2:
        return PolicySupervision(record.reference_policy, "field_weak_single_evidence", 0)

    supervision_graph = edges if isinstance(edges, PolicySupervisionGraph) else build_policy_supervision_graph(edges)
    adjacency = supervision_graph.adjacency

    start = gold[0]
    distance = {start: 0}
    predecessors: dict[str, list[tuple[str, ProtocolEdge, bool]]] = defaultdict(list)
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if distance[node] >= record.reference_policy.max_hops:
            continue
        for neighbor, edge, forward in adjacency.get(node, ()):
            next_distance = distance[node] + 1
            if neighbor not in distance:
                distance[neighbor] = next_distance
                queue.append(neighbor)
            if distance.get(neighbor) == next_distance:
                predecessors[neighbor].append((node, edge, forward))

    if any(target not in distance for target in gold[1:]):
        return PolicySupervision(record.reference_policy, "field_weak_no_explicit_path", 0)

    families: set[str] = set()
    directions: set[str] = set()
    temporal_directions: set[str] = set()
    path_counts = {start: 1}
    for node in sorted(distance, key=lambda item: distance[item]):
        if node == start:
            continue
        path_counts[node] = sum(path_counts.get(previous, 0) for previous, _, _ in predecessors.get(node, ()))
    shortest_path_count = sum(path_counts[target] for target in gold[1:])
    visited_states: set[tuple[str, str]] = set()
    for target in gold[1:]:
        frontier = [target]
        while frontier:
            node = frontier.pop()
            state = (target, node)
            if state in visited_states or node == start:
                continue
            visited_states.add(state)
            for previous, edge, traversed_forward in predecessors.get(node, ()):
                if distance.get(previous, -1) + 1 != distance[node]:
                    continue
                family = edge.resolved_family()
                families.add(family)
                if edge.direction == "both":
                    directions.add("both")
                else:
                    directions.add("forward" if traversed_forward else "reverse")
                if family == "temporal":
                    relation = normalize_relation(edge.relation)
                    future_relation = relation in {"after", "temporal_next", "session_next", "turn_next"}
                    past_relation = relation in {"before", "temporal_prev", "session_prev", "turn_prev"}
                    if future_relation or past_relation:
                        is_future = future_relation if traversed_forward else past_relation
                        temporal_directions.add("future_only" if is_future else "past_only")
                frontier.append(previous)

    if not families:
        return PolicySupervision(record.reference_policy, "field_weak_empty_path", 0)
    direction = next(iter(directions)) if len(directions) == 1 else "both"
    temporal_constraint = next(iter(temporal_directions)) if len(temporal_directions) == 1 else "none"
    max_hops = max(distance[target] for target in gold[1:])
    return PolicySupervision(
        ReferencePolicy(
            allowed_families=tuple(sorted(families)),
            direction=direction,
            temporal_constraint=temporal_constraint,
            max_hops=max_hops,
        ),
        "gold_shortest_paths",
        shortest_path_count,
    )


class _ConstantOrLogistic:
    def __init__(self) -> None:
        self.constant_: str | None = None
        self.model_: LogisticRegression | None = None

    def fit(self, features: np.ndarray, labels: Sequence[str]) -> "_ConstantOrLogistic":
        unique = sorted(set(labels))
        if len(unique) == 1:
            self.constant_ = unique[0]
            self.model_ = None
        else:
            self.constant_ = None
            self.model_ = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=0,
            ).fit(features, labels)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.constant_ is not None:
            return np.asarray([self.constant_] * len(features), dtype=object)
        if self.model_ is None:
            raise RuntimeError("Policy target model has not been fitted")
        return self.model_.predict(features)


class SharedQueryToSupportPolicy:
    def __init__(self, family_threshold: float = 0.5, default_max_hops: int = 2) -> None:
        if not 0 < family_threshold < 1:
            raise ValueError("family_threshold must be between zero and one")
        self.family_threshold = float(family_threshold)
        self.default_max_hops = int(default_max_hops)
        self.scaler = StandardScaler()
        self.family_encoder = MultiLabelBinarizer(classes=list(COMMON_RELATION_FAMILIES))
        self.family_model = OneVsRestClassifier(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)
        )
        self.direction_model = _ConstantOrLogistic()
        self.temporal_model = _ConstantOrLogistic()
        self.fitted_ = False

    def fit(
        self,
        query_embeddings: np.ndarray,
        reference_policies: Sequence[ReferencePolicy],
    ) -> "SharedQueryToSupportPolicy":
        features = np.asarray(query_embeddings, dtype=np.float32)
        if features.ndim != 2 or len(features) != len(reference_policies):
            raise ValueError("query_embeddings and reference_policies must have matching rows")
        if len(features) < 3:
            raise ValueError("At least three training queries are required")
        scaled = self.scaler.fit_transform(features)
        family_targets = self.family_encoder.fit_transform(
            [policy.allowed_families for policy in reference_policies]
        )
        if np.any(family_targets.sum(axis=0) == 0):
            present = family_targets.sum(axis=0) > 0
            self.active_family_indices_ = np.flatnonzero(present)
            self.family_model.fit(scaled, family_targets[:, present])
        else:
            self.active_family_indices_ = np.arange(family_targets.shape[1])
            self.family_model.fit(scaled, family_targets)
        self.direction_model.fit(scaled, [policy.direction for policy in reference_policies])
        self.temporal_model.fit(scaled, [policy.temporal_constraint for policy in reference_policies])
        self.fitted_ = True
        return self

    def predict(self, query_embeddings: np.ndarray) -> list[PredictedPolicy]:
        if not self.fitted_:
            raise RuntimeError("SharedQueryToSupportPolicy has not been fitted")
        features = np.asarray(query_embeddings, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("query_embeddings must be a two-dimensional array")
        scaled = self.scaler.transform(features)
        active_probabilities = self.family_model.predict_proba(scaled)
        if active_probabilities.ndim == 1:
            active_probabilities = active_probabilities[:, None]
        probabilities = np.zeros((len(features), len(self.family_encoder.classes_)), dtype=np.float32)
        probabilities[:, self.active_family_indices_] = active_probabilities
        directions = self.direction_model.predict(scaled)
        temporal = self.temporal_model.predict(scaled)
        predictions: list[PredictedPolicy] = []
        for row, direction, temporal_constraint in zip(probabilities, directions, temporal):
            selected = [
                str(name)
                for name, probability in zip(self.family_encoder.classes_, row)
                if probability >= self.family_threshold
            ]
            if not selected:
                selected = [str(self.family_encoder.classes_[int(np.argmax(row))])]
            predictions.append(
                PredictedPolicy(
                    allowed_families=tuple(selected),
                    direction=str(direction),
                    temporal_constraint=str(temporal_constraint),
                    max_hops=self.default_max_hops,
                    family_probabilities={
                        str(name): float(probability)
                        for name, probability in zip(self.family_encoder.classes_, row)
                    },
                )
            )
        return predictions


class _BinarySchemaAdapter:
    def __init__(self) -> None:
        self.constant_: float | None = None
        self.model_: LogisticRegression | None = None

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> "_BinarySchemaAdapter":
        unique = sorted(set(int(value) for value in labels))
        if len(unique) == 1:
            self.constant_ = float(unique[0])
            self.model_ = None
        else:
            self.constant_ = None
            self.model_ = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.25, random_state=0).fit(
                features, labels
            )
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.constant_ is not None:
            return np.full(len(features), self.constant_, dtype=np.float32)
        if self.model_ is None:
            raise RuntimeError("Schema adapter has not been fitted")
        return self.model_.predict_proba(features)[:, 1].astype(np.float32)


def _schema_adapter_features(predictions: Sequence[PredictedPolicy]) -> np.ndarray:
    direction_names = ("forward", "reverse", "both")
    temporal_names = ("none", "past_only", "future_only")
    rows = []
    for prediction in predictions:
        rows.append(
            [prediction.family_probabilities.get(name, 0.0) for name in COMMON_RELATION_FAMILIES]
            + [float(prediction.direction == name) for name in direction_names]
            + [float(prediction.temporal_constraint == name) for name in temporal_names]
            + [float(prediction.max_hops)]
        )
    return np.asarray(rows, dtype=np.float32)


class SchemaPolicyAdapter:
    """Small dataset schema calibrator over frozen shared-policy outputs."""

    def __init__(self, family_threshold: float = 0.5) -> None:
        self.family_threshold = float(family_threshold)
        self.family_models = [_BinarySchemaAdapter() for _ in COMMON_RELATION_FAMILIES]
        self.direction_model = _ConstantOrLogistic()
        self.temporal_model = _ConstantOrLogistic()
        self.hops_model = _ConstantOrLogistic()
        self.fitted_ = False

    def fit(
        self,
        base_predictions: Sequence[PredictedPolicy],
        targets: Sequence[ReferencePolicy],
    ) -> "SchemaPolicyAdapter":
        features = _schema_adapter_features(base_predictions)
        if len(features) != len(targets) or len(features) < 3:
            raise ValueError("Schema adapter predictions and targets must contain at least three matching rows")
        for family, model in zip(COMMON_RELATION_FAMILIES, self.family_models):
            model.fit(features, [int(family in target.allowed_families) for target in targets])
        self.direction_model.fit(features, [target.direction for target in targets])
        self.temporal_model.fit(features, [target.temporal_constraint for target in targets])
        self.hops_model.fit(features, [str(target.max_hops) for target in targets])
        self.fitted_ = True
        return self

    def predict(self, base_predictions: Sequence[PredictedPolicy]) -> list[PredictedPolicy]:
        if not self.fitted_:
            raise RuntimeError("SchemaPolicyAdapter has not been fitted")
        features = _schema_adapter_features(base_predictions)
        probabilities = np.column_stack([model.predict_proba(features) for model in self.family_models])
        directions = self.direction_model.predict(features)
        temporal = self.temporal_model.predict(features)
        hops = self.hops_model.predict(features)
        adapted = []
        for row, direction, temporal_constraint, max_hops in zip(probabilities, directions, temporal, hops):
            selected = [
                family for family, probability in zip(COMMON_RELATION_FAMILIES, row)
                if probability >= self.family_threshold
            ]
            if not selected:
                selected = [COMMON_RELATION_FAMILIES[int(np.argmax(row))]]
            adapted.append(PredictedPolicy(
                allowed_families=tuple(selected),
                direction=str(direction),
                temporal_constraint=str(temporal_constraint),
                max_hops=int(max_hops),
                family_probabilities={family: float(probability) for family, probability in zip(COMMON_RELATION_FAMILIES, row)},
            ))
        return adapted


class AdaptedQueryToSupportPolicy:
    def __init__(self, shared_policy: SharedQueryToSupportPolicy, adapter: SchemaPolicyAdapter) -> None:
        self.shared_policy = shared_policy
        self.adapter = adapter

    def predict(self, query_embeddings: np.ndarray) -> list[PredictedPolicy]:
        return self.adapter.predict(self.shared_policy.predict(query_embeddings))


def policy_compatible_edges(
    edges: Iterable[ProtocolEdge],
    policy: PredictedPolicy | ReferencePolicy,
) -> list[ProtocolEdge]:
    return [edge for edge in edges if edge_is_policy_compatible(edge, policy)]


def edge_is_policy_compatible(
    edge: ProtocolEdge,
    policy: PredictedPolicy | ReferencePolicy,
) -> bool:
    if edge.resolved_family() not in set(policy.allowed_families):
        return False
    if policy.direction == "forward" and edge.direction not in {"forward", "both"}:
        return False
    if policy.direction == "reverse" and edge.direction not in {"reverse", "both"}:
        return False
    if edge.resolved_family() != "temporal" or policy.temporal_constraint == "none":
        return True
    relation = str(edge.relation).lower()
    if policy.temporal_constraint == "past_only":
        return relation in {"before", "temporal_prev", "session_prev", "turn_prev"} or edge.direction == "reverse"
    if policy.temporal_constraint == "future_only":
        return relation in {"after", "temporal_next", "session_next", "turn_next"} or edge.direction == "forward"
    return False


def policy_compatibility_score(
    edges: Iterable[ProtocolEdge],
    policy: PredictedPolicy,
) -> float:
    edge_list = list(edges)
    if not edge_list:
        return 0.0
    scores = [policy.family_probabilities.get(edge.resolved_family(), 0.0) for edge in edge_list]
    return float(np.mean(scores))
