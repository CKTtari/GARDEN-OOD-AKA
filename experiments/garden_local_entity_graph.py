"""Local NER and deterministic entity/coreference graph construction."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from garden_protocol import EdgeLayer, ProtocolEdge


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "processed" / "garden_relation_verifier"
NER_MODEL = "dslim/bert-base-NER"
NER_THRESHOLD = 0.80
_NON_ENTITY = re.compile(r"[^a-z0-9]+")


def normalize_entity(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).strip().lower()
    value = re.sub(r"(?:'s|’s)$", "", value)
    value = _NON_ENTITY.sub(" ", value)
    return " ".join(value.split())


def _load_ner():
    import torch
    from transformers import pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Local NER preprocessing requires a CUDA device")
    print(f"  load local NER verifier {NER_MODEL} on {torch.cuda.get_device_name(0)}", flush=True)
    return pipeline(
        "token-classification",
        model=NER_MODEL,
        aggregation_strategy="simple",
        device=0,
    )


def _entity_cache(nodes: Mapping[str, Mapping[str, object]]) -> dict[str, list[dict[str, object]]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "locomo_turn_entities_dslim-bert-base-NER.json"
    cached: dict[str, list[dict[str, object]]] = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model") != NER_MODEL or float(payload.get("threshold", -1)) != NER_THRESHOLD:
            raise ValueError(f"LoCoMo entity cache protocol mismatch: {path}")
        cached = {str(key): list(value) for key, value in payload.get("nodes", {}).items()}

    turn_ids = sorted(
        node_id for node_id, node in nodes.items()
        if node.get("node_kind") == "turn" and str(node.get("text", "")).strip()
    )
    missing = [node_id for node_id in turn_ids if node_id not in cached]
    if missing:
        verifier = _load_ner()
        texts = [str(nodes[node_id]["text"]) for node_id in missing]
        print(f"  LoCoMo local NER: {len(missing)} uncached real turns", flush=True)
        predictions = verifier(texts, batch_size=32)
        for node_id, entities in zip(missing, predictions, strict=True):
            kept = []
            for entity in entities:
                surface = str(entity["word"]).strip()
                normalized = normalize_entity(surface)
                score = float(entity["score"])
                if normalized and score >= NER_THRESHOLD:
                    kept.append(
                        {
                            "surface": surface,
                            "normalized": normalized,
                            "type": str(entity["entity_group"]),
                            "score": score,
                        }
                    )
            cached[node_id] = kept
            if len(cached) % 500 == 0:
                print(f"  LoCoMo local NER cached {len(cached)}/{len(turn_ids)} turns", flush=True)
        path.write_text(
            json.dumps(
                {"model": NER_MODEL, "threshold": NER_THRESHOLD, "nodes": cached},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  LoCoMo local NER cache written: {path.relative_to(ROOT)}", flush=True)
    return {node_id: cached[node_id] for node_id in turn_ids}


def add_locomo_entity_graph(
    nodes: dict[str, dict[str, object]],
) -> tuple[dict[str, dict[str, object]], list[ProtocolEdge], dict[str, int]]:
    """Add entity hubs and verified mention edges without using query/qrel data.

    Explicit turn speakers provide deterministic conversational coreference.
    Other named entities come from a fixed local CoNLL-2003 NER model and are
    linked only by exact Unicode-normalized identity within each LoCoMo scene.
    """
    extracted = _entity_cache(nodes)
    mentions: dict[tuple[str, str], list[tuple[str, str, str, float]]] = defaultdict(list)
    speakers: dict[tuple[str, str], list[str]] = defaultdict(list)
    for node_id, entities in extracted.items():
        node = nodes[node_id]
        scene_id = str(node_id).split("::", 1)[0]
        for entity in entities:
            mentions[(scene_id, str(entity["normalized"]))].append(
                (node_id, str(entity["surface"]), str(entity["type"]), float(entity["score"]))
            )
        speaker = str(node.get("speaker", "")).strip()
        normalized_speaker = normalize_entity(speaker)
        if normalized_speaker:
            speakers[(scene_id, normalized_speaker)].append(node_id)

    edges: list[ProtocolEdge] = []
    entity_nodes = 0
    ner_edges = 0
    coreference_edges = 0
    keys = sorted(set(mentions) | set(speakers))
    for scene_id, normalized in keys:
        ner_mentions = mentions.get((scene_id, normalized), [])
        speaker_turns = speakers.get((scene_id, normalized), [])
        all_turns = sorted(
            set([node_id for node_id, _, _, _ in ner_mentions] + speaker_turns),
            key=lambda node_id: (
                int(nodes[node_id].get("session_position", -1)),
                int(nodes[node_id].get("turn_position", -1)),
                node_id,
            ),
        )
        if not all_turns:
            continue
        first = nodes[all_turns[0]]
        canonical = next((surface for _, surface, _, _ in ner_mentions), normalized)
        entity_id = f"{scene_id}::entity::{normalized}"
        if entity_id in nodes:
            raise ValueError(f"Duplicate derived LoCoMo entity node: {entity_id}")
        nodes[entity_id] = {
            "id": entity_id,
            "node_id": entity_id,
            "node_kind": "entity",
            "text": canonical,
            "title": canonical,
            "timestamp": first.get("timestamp"),
            "session_position": int(first.get("session_position", -1)),
            "turn_position": -1,
            "entity_normalized": normalized,
            "entity_types": sorted({entity_type for _, _, entity_type, _ in ner_mentions}),
            "derived_by": NER_MODEL if ner_mentions else "locomo_speaker_metadata",
        }
        entity_nodes += 1

        best_ner: dict[str, tuple[str, float]] = {}
        for node_id, surface, _, score in ner_mentions:
            if node_id not in best_ner or score > best_ner[node_id][1]:
                best_ner[node_id] = (surface, score)
        for node_id, (surface, score) in sorted(best_ner.items()):
            edges.append(
                ProtocolEdge(
                    source=entity_id,
                    target=node_id,
                    relation="entity_link",
                    origin="local_ner_verifier",
                    provenance_id=f"locomo-ner:{entity_id}:{node_id}",
                    confidence=score,
                    verified=True,
                    source_span=surface,
                    direction="both",
                    layer=EdgeLayer.SUPPORT,
                )
            )
            ner_edges += 1
        for node_id in sorted(set(speaker_turns)):
            edges.append(
                ProtocolEdge(
                    source=entity_id,
                    target=node_id,
                    relation="coreference",
                    origin="dataset_metadata",
                    provenance_id=f"locomo-speaker:{entity_id}:{node_id}",
                    confidence=1.0,
                    verified=True,
                    source_span=str(nodes[node_id].get("speaker", "")),
                    direction="both",
                    layer=EdgeLayer.SUPPORT,
                )
            )
            coreference_edges += 1
    return nodes, edges, {
        "entity_nodes": entity_nodes,
        "ner_entity_edges": ner_edges,
        "speaker_coreference_edges": coreference_edges,
    }
