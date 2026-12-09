"""Automatic relation verification for candidate and support graph layers."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Mapping

from garden_protocol import EdgeLayer, ProtocolEdge


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TRUSTED_ORIGINS = {"dataset_metadata", "gold_evidence", "deterministic_rule"}


@dataclass(frozen=True)
class VerificationDecision:
    edge: ProtocolEdge
    passed: bool
    reason: str


def _entity_tokens(node_id: str, node: Mapping[str, object]) -> set[str]:
    title = str(node.get("title", node_id))
    return {token for token in _TOKEN_RE.findall(title.lower()) if len(token) >= 3}


def _text_tokens(node: Mapping[str, object]) -> set[str]:
    return {token for token in _TOKEN_RE.findall(str(node.get("text", "")).lower()) if len(token) >= 3}


def verify_relation(
    edge: ProtocolEdge,
    nodes: Mapping[str, Mapping[str, object]],
    *,
    nli_score: float | None = None,
    nli_threshold: float = 0.7,
) -> VerificationDecision:
    """Promote only automatically supported relations into the support layer."""
    if edge.source not in nodes or edge.target not in nodes:
        return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "missing_endpoint")
    if edge.origin in _TRUSTED_ORIGINS:
        return VerificationDecision(replace(edge, verified=True, layer=EdgeLayer.SUPPORT), True, "trusted_dataset_rule")

    family = edge.resolved_family()
    if edge.direction not in {"forward", "reverse", "both"}:
        return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "invalid_direction")
    if family in {"entity", "coreference"}:
        source_tokens = _text_tokens(nodes[edge.source]) | _entity_tokens(edge.source, nodes[edge.source])
        target_tokens = _entity_tokens(edge.target, nodes[edge.target])
        shared = source_tokens & target_tokens
        if shared and edge.source_span:
            confidence = max(float(edge.confidence), min(0.95, 0.6 + 0.05 * len(shared)))
            return VerificationDecision(
                replace(edge, confidence=confidence, verified=True, layer=EdgeLayer.SUPPORT),
                True,
                "normalized_entity_match",
            )
        return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "entity_match_missing")
    if family == "factual":
        if not edge.source_span:
            return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "source_span_missing")
        if nli_score is None:
            return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "nli_score_required")
        passed = float(nli_score) >= float(nli_threshold)
        return VerificationDecision(
            replace(
                edge,
                confidence=float(nli_score),
                verified=passed,
                layer=EdgeLayer.SUPPORT if passed else EdgeLayer.CANDIDATE,
            ),
            passed,
            "nli_pass" if passed else "nli_below_threshold",
        )
    return VerificationDecision(replace(edge, verified=False, layer=EdgeLayer.CANDIDATE), False, "candidate_only_relation")
