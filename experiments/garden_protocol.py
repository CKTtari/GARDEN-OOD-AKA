"""Shared data and labeling protocol for GARDEN experiments."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Sequence


class SupportLabel(str, Enum):
    ID = "id"
    COVERAGE_OOD = "coverage_ood"
    STRUCTURAL_OOD = "structural_ood"


class EdgeLayer(str, Enum):
    CANDIDATE = "candidate"
    SUPPORT = "support"


class GraphView(str, Enum):
    METADATA_ONLY = "metadata_only"
    ALL_EXTRACTED = "all_extracted"
    VERIFIED_SUPPORT = "verified_support"


COMMON_RELATION_FAMILIES = (
    "containment",
    "source",
    "temporal",
    "entity",
    "coreference",
    "factual",
    "navigation",
)

_RELATION_FAMILY_ALIASES = {
    "contains": "containment",
    "belongs_to": "containment",
    "document_sentence": "containment",
    "session_turn": "containment",
    "source": "source",
    "source_next": "source",
    "category_next": "source",
    "provenance": "source",
    "cites": "source",
    "temporal_next": "temporal",
    "session_next": "temporal",
    "turn_next": "temporal",
    "before": "temporal",
    "after": "temporal",
    "same_entity": "entity",
    "entity_link": "entity",
    "coreference": "coreference",
    "hyperlink": "navigation",
    "hyperlink_stub": "navigation",
    "keyword_bridge": "navigation",
    "title_mention": "navigation",
    "semantic_neighbor": "navigation",
}

_CANDIDATE_ONLY_RELATIONS = {
    "keyword_bridge",
    "title_mention",
    "semantic_neighbor",
    "lexical_overlap",
    "hyperlink_stub",
}


def normalize_relation(relation: str) -> str:
    return "_".join(str(relation).strip().lower().replace("-", "_").split())


def relation_family(relation: str) -> str:
    normalized = normalize_relation(relation)
    if normalized.startswith("evidence_") or normalized.startswith("verified_"):
        return "factual"
    return _RELATION_FAMILY_ALIASES.get(normalized, "factual")


@dataclass(frozen=True)
class ReferencePolicy:
    allowed_families: tuple[str, ...]
    direction: str = "forward"
    temporal_constraint: str = "none"
    max_hops: int = 2

    def __post_init__(self) -> None:
        unknown = sorted(set(self.allowed_families) - set(COMMON_RELATION_FAMILIES))
        if unknown:
            raise ValueError(f"Unknown relation families: {unknown}")
        if self.direction not in {"forward", "reverse", "both"}:
            raise ValueError(f"Unsupported direction: {self.direction}")
        if self.temporal_constraint not in {"none", "past_only", "future_only"}:
            raise ValueError(f"Unsupported temporal constraint: {self.temporal_constraint}")
        if self.max_hops < 0:
            raise ValueError("max_hops must be non-negative")


@dataclass(frozen=True)
class ProtocolEdge:
    source: str
    target: str
    relation: str
    origin: str
    provenance_id: str
    confidence: float = 1.0
    verified: bool = False
    source_span: str | None = None
    direction: str = "forward"
    layer: EdgeLayer | None = None
    family: str | None = None
    evaluation_only: bool = False

    def resolved_family(self) -> str:
        return self.family or relation_family(self.relation)

    def resolved_layer(self, min_confidence: float = 0.5) -> EdgeLayer:
        if self.layer is not None:
            return self.layer
        normalized = normalize_relation(self.relation)
        if normalized in _CANDIDATE_ONLY_RELATIONS:
            return EdgeLayer.CANDIDATE
        if self.origin in {"dataset_metadata", "gold_evidence", "deterministic_rule"}:
            return EdgeLayer.SUPPORT
        if self.verified and self.confidence >= min_confidence:
            return EdgeLayer.SUPPORT
        return EdgeLayer.CANDIDATE


@dataclass(frozen=True)
class ProtocolQuery:
    record_id: str
    query: str
    gold_evidence_ids: tuple[str, ...]
    snapshot_evidence_ids: tuple[str, ...]
    reference_policy: ReferencePolicy
    valid_support_path: bool
    label: SupportLabel
    joint_ood: bool = False
    task_type: str = "qa"
    metadata: Mapping[str, object] = field(default_factory=dict)


def classify_support(
    gold_evidence_ids: Iterable[str],
    snapshot_evidence_ids: Iterable[str],
    valid_support_path: bool,
) -> SupportLabel:
    gold = {str(item) for item in gold_evidence_ids if str(item)}
    snapshot = {str(item) for item in snapshot_evidence_ids if str(item)}
    if not gold:
        raise ValueError("A protocol query must have at least one gold evidence id")
    if not gold.issubset(snapshot):
        return SupportLabel.COVERAGE_OOD
    if not valid_support_path:
        return SupportLabel.STRUCTURAL_OOD
    return SupportLabel.ID


def make_protocol_query(
    *,
    record_id: str,
    query: str,
    gold_evidence_ids: Iterable[str],
    snapshot_evidence_ids: Iterable[str],
    reference_policy: ReferencePolicy,
    valid_support_path: bool,
    joint_ood: bool = False,
    task_type: str = "qa",
    metadata: Mapping[str, object] | None = None,
) -> ProtocolQuery:
    gold = tuple(sorted({str(item) for item in gold_evidence_ids if str(item)}))
    snapshot = tuple(sorted({str(item) for item in snapshot_evidence_ids if str(item)}))
    label = classify_support(gold, snapshot, valid_support_path)
    if label == SupportLabel.ID and joint_ood:
        raise ValueError("joint_ood is only valid for OOD records")
    return ProtocolQuery(
        record_id=str(record_id),
        query=str(query),
        gold_evidence_ids=gold,
        snapshot_evidence_ids=snapshot,
        reference_policy=reference_policy,
        valid_support_path=bool(valid_support_path),
        label=label,
        joint_ood=bool(joint_ood),
        task_type=str(task_type),
        metadata=dict(metadata or {}),
    )


def edge_in_view(edge: ProtocolEdge, view: GraphView, min_confidence: float = 0.5) -> bool:
    layer = edge.resolved_layer(min_confidence=min_confidence)
    if view == GraphView.ALL_EXTRACTED:
        return True
    if view == GraphView.VERIFIED_SUPPORT:
        return layer == EdgeLayer.SUPPORT
    if view == GraphView.METADATA_ONLY:
        return layer == EdgeLayer.SUPPORT and edge.origin in {
            "dataset_metadata",
            "gold_evidence",
            "deterministic_rule",
        }
    raise ValueError(f"Unsupported graph view: {view}")


def graph_view_edges(
    edges: Iterable[ProtocolEdge],
    view: GraphView,
    min_confidence: float = 0.5,
) -> list[ProtocolEdge]:
    return [edge for edge in edges if edge_in_view(edge, view, min_confidence=min_confidence)]


def reachable_nodes(
    start_nodes: Iterable[str],
    edges: Iterable[ProtocolEdge],
    policy: ReferencePolicy,
) -> set[str]:
    allowed = set(policy.allowed_families)
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.resolved_layer() != EdgeLayer.SUPPORT or edge.resolved_family() not in allowed:
            continue
        relation = normalize_relation(edge.relation)
        if edge.resolved_family() == "temporal" and policy.temporal_constraint == "past_only":
            if relation in {"after", "temporal_next", "session_next", "turn_next"}:
                continue
        if edge.resolved_family() == "temporal" and policy.temporal_constraint == "future_only":
            if relation in {"before", "temporal_prev", "session_prev", "turn_prev"}:
                continue
        if policy.direction in {"forward", "both"} or edge.direction == "both":
            adjacency[edge.source].append(edge.target)
        if policy.direction in {"reverse", "both"} or edge.direction == "both":
            adjacency[edge.target].append(edge.source)
    visited = {str(node) for node in start_nodes}
    queue = deque((node, 0) for node in visited)
    while queue:
        node, depth = queue.popleft()
        if depth >= policy.max_hops:
            continue
        for neighbor in adjacency.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
    return visited


def deterministic_stratified_split(
    records: Sequence[ProtocolQuery],
    *,
    train_ratio: float = 0.5,
    validation_ratio: float = 0.25,
    seed: int = 13,
) -> dict[str, list[int]]:
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must be positive and sum to less than one")
    by_label: dict[SupportLabel, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_label[record.label].append(index)
    partitions = {"train": [], "validation": [], "test": []}
    for label, indices in by_label.items():
        if len(indices) < 3:
            raise ValueError(f"Label {label.value} needs at least three records for a three-way split")
        ordered = sorted(
            indices,
            key=lambda idx: hashlib.blake2b(
                f"{seed}:{records[idx].record_id}".encode("utf-8"), digest_size=16
            ).digest(),
        )
        train_end = max(1, int(len(ordered) * train_ratio))
        val_end = max(train_end + 1, int(len(ordered) * (train_ratio + validation_ratio)))
        val_end = min(val_end, len(ordered) - 1)
        partitions["train"].extend(ordered[:train_end])
        partitions["validation"].extend(ordered[train_end:val_end])
        partitions["test"].extend(ordered[val_end:])
    for name in partitions:
        partitions[name].sort()
        if not partitions[name]:
            raise ValueError(f"Deterministic split produced an empty {name} partition")
    return partitions


def deterministic_grouped_split(
    records: Sequence[ProtocolQuery],
    group_ids: Sequence[str],
    *,
    train_ratio: float = 0.5,
    validation_ratio: float = 0.25,
    seed: int = 13,
) -> dict[str, list[int]]:
    """Split whole provenance groups without leaking a scene across partitions."""
    if len(records) != len(group_ids):
        raise ValueError("records and group_ids must have the same length")
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must be positive and sum to less than one")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        groups[str(group_id)].append(index)
    if len(groups) < 3:
        raise ValueError("A three-way grouped split needs at least three groups")
    ordered = sorted(
        groups,
        key=lambda group_id: hashlib.blake2b(
            f"{seed}:{group_id}".encode("utf-8"), digest_size=16
        ).digest(),
    )
    train_end = max(1, int(len(ordered) * train_ratio))
    validation_end = max(train_end + 1, int(len(ordered) * (train_ratio + validation_ratio)))
    validation_end = min(validation_end, len(ordered) - 1)
    assignments = {
        "train": ordered[:train_end],
        "validation": ordered[train_end:validation_end],
        "test": ordered[validation_end:],
    }
    partitions = {
        name: sorted(index for group_id in selected for index in groups[group_id])
        for name, selected in assignments.items()
    }
    if any(not indices for indices in partitions.values()):
        raise ValueError("Deterministic grouped split produced an empty partition")
    return partitions


def audit_protocol(
    records: Sequence[ProtocolQuery],
    edges: Sequence[ProtocolEdge] = (),
    *,
    min_confidence: float = 0.5,
) -> dict[str, object]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    label_counts: Counter[str] = Counter()
    joint_counts: Counter[str] = Counter()
    for record in records:
        if record.record_id in seen_ids:
            errors.append(f"duplicate record_id: {record.record_id}")
        seen_ids.add(record.record_id)
        expected = classify_support(
            record.gold_evidence_ids,
            record.snapshot_evidence_ids,
            record.valid_support_path,
        )
        if expected != record.label:
            errors.append(
                f"label mismatch for {record.record_id}: expected={expected.value} actual={record.label.value}"
            )
        if record.joint_ood and record.label == SupportLabel.ID:
            errors.append(f"joint_ood record is ID: {record.record_id}")
        label_counts[record.label.value] += 1
        joint_counts["joint_ood" if record.joint_ood else "not_joint_ood"] += 1

    edge_layer_counts: Counter[str] = Counter()
    edge_origin_counts: Counter[str] = Counter()
    for edge in edges:
        layer = edge.resolved_layer(min_confidence=min_confidence)
        edge_layer_counts[layer.value] += 1
        edge_origin_counts[edge.origin] += 1
        if not edge.source or not edge.target or edge.source == edge.target:
            errors.append(f"invalid edge endpoints: {edge.source!r}->{edge.target!r}")
        if not edge.provenance_id:
            errors.append(f"missing edge provenance: {edge.source}->{edge.target}")
        if layer == EdgeLayer.SUPPORT and edge.origin == "extracted_relation":
            if not edge.verified or edge.confidence < min_confidence or not edge.source_span:
                errors.append(f"unverified extracted support edge: {edge.source}->{edge.target}")

    if errors:
        preview = "; ".join(errors[:10])
        raise ValueError(f"Protocol audit failed with {len(errors)} error(s): {preview}")
    return {
        "records": len(records),
        "label_counts": dict(sorted(label_counts.items())),
        "joint_counts": dict(sorted(joint_counts.items())),
        "edges": len(edges),
        "edge_layer_counts": dict(sorted(edge_layer_counts.items())),
        "edge_origin_counts": dict(sorted(edge_origin_counts.items())),
    }


def protocol_query_to_dict(record: ProtocolQuery) -> dict[str, object]:
    payload = asdict(record)
    payload["label"] = record.label.value
    payload["reference_policy"] = asdict(record.reference_policy)
    return payload
