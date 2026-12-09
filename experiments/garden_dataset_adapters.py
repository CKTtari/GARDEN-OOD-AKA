"""Dataset adapters for the benchmark QA and evidence workloads.

The dataset loaders reuse the benchmark runners' raw-data and graph builders
graph builders.  The extension loaders follow the corresponding archived
scripts in ``the archived experiment directory`` but use the new support protocol.
The adapters only construct deterministic protocol records and graph metadata.
They do not encode text or fit an OOD detector; that separation keeps dataset
selection independent of test-set model performance.
"""

from __future__ import annotations

import json
import csv
import hashlib
import io
import os
import pickle
import re
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import urlparse

from garden_protocol import (
    COMMON_RELATION_FAMILIES,
    GraphView,
    ProtocolEdge,
    ProtocolQuery,
    ReferencePolicy,
    SupportLabel,
    audit_protocol,
    deterministic_grouped_split,
    deterministic_stratified_split,
    graph_view_edges,
    make_protocol_query,
    reachable_nodes,
)
from garden_relation_verifier import verify_relation
from garden_local_entity_graph import add_locomo_entity_graph


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}


@dataclass
class DatasetBundle:
    name: str
    records: list[ProtocolQuery]
    nodes: dict[str, dict[str, object]]
    edges: list[ProtocolEdge]
    metadata: dict[str, object] = field(default_factory=dict)

    def audit(self) -> dict[str, object]:
        return audit_protocol(self.records, self.edges)

    def graph_edges(self, view: GraphView = GraphView.VERIFIED_SUPPORT) -> list[ProtocolEdge]:
        return graph_view_edges(self.edges, view)


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(str(text).lower()) if token not in _STOPWORDS}


def _prefix_tokens(text: str, limit: int = 256) -> set[str]:
    """Bound relation extraction work per document without changing node text."""
    return {
        token
        for token in _TOKEN_RE.findall(str(text).lower())[:limit]
        if token not in _STOPWORDS
    }


def _stable_memory_ids(node_ids: Iterable[str], memory_fraction: float, seed: int) -> set[str]:
    if not 0 < memory_fraction < 1:
        raise ValueError("memory_fraction must be between zero and one")
    # Sorted IDs plus a local deterministic permutation avoids random state and
    # keeps the snapshot fixed across Python processes and machines.
    import hashlib

    ordered = sorted(str(item) for item in node_ids)
    ranked = sorted(
        ordered,
        key=lambda item: hashlib.blake2b(
            f"{seed}:{item}".encode("utf-8"), digest_size=16
        ).digest(),
    )
    count = max(1, min(len(ranked) - 1, int(len(ranked) * memory_fraction)))
    return set(ranked[:count])


def _build_entity_edges(
    nodes: Mapping[str, Mapping[str, object]],
    max_edges_per_node: int = 2,
    max_token_fanout: int = 16,
) -> list[ProtocolEdge]:
    """Build deterministic title/entity links from document text.

    These links are deterministic extraction results. Keyword bridges remain a
    separate candidate-only relation and are intentionally not created here.
    """
    title_tokens: dict[str, set[str]] = {node_id: _tokens(node_id) for node_id in nodes}
    inverted: dict[str, list[str]] = defaultdict(list)
    for node_id, tokens in title_tokens.items():
        for token in tokens:
            if len(token) >= 3:
                inverted[token].append(node_id)
    edges: list[ProtocolEdge] = []
    for source, node in nodes.items():
        text_tokens = _prefix_tokens(str(node.get("text", "")), limit=64)
        overlap: dict[str, int] = defaultdict(int)
        for token in text_tokens:
            postings = inverted.get(token, [])
            if len(postings) > max_token_fanout:
                continue
            for target in postings:
                if target != source:
                    overlap[target] += 1
        ranked = sorted(overlap.items(), key=lambda pair: (-pair[1], pair[0]))[:max_edges_per_node]
        for target, count in ranked:
            if count <= 0:
                continue
            candidate = ProtocolEdge(
                source=source,
                target=target,
                relation="entity_link",
                origin="extracted_relation",
                provenance_id=f"entity-link:{source}:{target}",
                confidence=min(1.0, 0.5 + count / 10.0),
                verified=False,
                source_span=f"token_overlap={count}",
            )
            edges.append(verify_relation(candidate, nodes).edge)
    return edges


def _build_keyword_edges(
    nodes: Mapping[str, Mapping[str, object]],
    max_edges_per_node: int = 2,
    max_token_fanout: int = 16,
) -> list[ProtocolEdge]:
    node_ids = sorted(nodes)
    token_sets = {node_id: _prefix_tokens(str(nodes[node_id].get("text", "")), limit=64) for node_id in node_ids}
    inverted: dict[str, list[str]] = defaultdict(list)
    for node_id, tokens in token_sets.items():
        for token in tokens:
            if len(token) >= 3:
                inverted[token].append(node_id)
    edges: list[ProtocolEdge] = []
    for source in node_ids:
        overlap: dict[str, int] = defaultdict(int)
        for token in token_sets[source]:
            postings = inverted.get(token, [])
            if len(postings) > max_token_fanout:
                continue
            for target in postings:
                if target != source:
                    overlap[target] += 1
        ranked = sorted(overlap.items(), key=lambda pair: (-pair[1], pair[0]))[:max_edges_per_node]
        for target, count in ranked:
            edges.append(
                ProtocolEdge(
                    source=source,
                    target=target,
                    relation="keyword_bridge",
                    origin="extracted_relation",
                    provenance_id=f"keyword-bridge:{source}:{target}",
                    confidence=min(1.0, count / 8.0),
                    verified=False,
                )
            )
    return edges


def _node_map(documents: Mapping[str, str], node_kind: str = "document") -> dict[str, dict[str, object]]:
    return {
        str(node_id): {
            "id": str(node_id),
            "title": str(node_id),
            "text": str(text),
            "node_kind": node_kind,
            "timestamp": None,
        }
        for node_id, text in documents.items()
    }


def _reference_policy(dataset: str = "") -> ReferencePolicy:
    key = str(dataset).lower()
    if key in {"longmemeval", "locomo"}:
        families = ("containment", "temporal", "entity", "coreference")
    elif key == "multihoprag":
        families = ("source", "temporal", "entity", "factual")
    elif key in {"fever", "scifact", "multifc"}:
        families = ("containment", "factual")
    elif key == "iirc":
        families = ("containment", "navigation", "entity")
    else:
        families = ("containment", "entity", "factual")
    return ReferencePolicy(families, direction="both", temporal_constraint="none", max_hops=2)


def _native_graph(
    record: Mapping[str, object],
) -> tuple[dict[str, dict[str, object]], list[ProtocolEdge], dict[int, str]]:
    """Convert a historical NetworkX record without changing its graph."""
    index_to_id: dict[int, str] = {}
    nodes: dict[str, dict[str, object]] = {}
    for index, node in enumerate(record["nodes"]):
        node_id = str(node["node_id"])
        index_to_id[index] = node_id
        nodes[node_id] = {**node, "id": node_id}
    edges: list[ProtocolEdge] = []
    for source, target, data in record["graph"].edges(data=True):
        relation = str(data.get("rel", "factual_relation"))
        candidate = relation in {"keyword_bridge", "semantic_neighbor", "title_mention"}
        edges.append(
            ProtocolEdge(
                source=index_to_id[int(source)],
                target=index_to_id[int(target)],
                relation=relation,
                origin="extracted_relation" if candidate else "dataset_metadata",
                provenance_id=f"{record['question_id']}:{source}:{target}:{relation}",
                confidence=float(data.get("weight", 1.0)),
                verified=not candidate,
            )
        )
    return nodes, edges, index_to_id


def _with_split_metadata(bundle: DatasetBundle, group_ids: list[str], seed: int) -> DatasetBundle:
    split = deterministic_grouped_split(bundle.records, group_ids, seed=seed)
    bundle.metadata["split_indices"] = split
    bundle.metadata["split_record_ids"] = {
        name: [bundle.records[index].record_id for index in indices]
        for name, indices in split.items()
    }
    bundle.metadata["audit"] = bundle.audit()
    return bundle


def _with_stratified_split_metadata(bundle: DatasetBundle, seed: int) -> DatasetBundle:
    split = deterministic_stratified_split(bundle.records, seed=seed)
    bundle.metadata["split_indices"] = split
    bundle.metadata["split_record_ids"] = {
        name: [bundle.records[index].record_id for index in indices]
        for name, indices in split.items()
    }
    bundle.metadata["audit"] = bundle.audit()
    return bundle


def _load_longmemeval(seed: int, memory_fraction: float) -> DatasetBundle:
    del memory_fraction
    import longmemeval_ood_detection_run as historical

    examples = historical.load_examples()
    nodes: dict[str, dict[str, object]] = {}
    edges: list[ProtocolEdge] = []
    records: list[ProtocolQuery] = []
    groups: list[str] = []
    policy = _reference_policy("longmemeval")
    paired = 0
    for example in examples:
        graph_record = historical.build_memory_record(example, granularity="session")
        graph_nodes, graph_edges, index_to_id = _native_graph(graph_record)
        root_id = f"{example['question_id']}::memory_root"
        graph_nodes[root_id] = {
            "id": root_id,
            "node_id": root_id,
            "node_kind": "memory_root",
            "text": "",
            "timestamp": None,
            "evaluation_only": True,
        }
        for node_id, node in graph_nodes.items():
            if node_id != root_id and node.get("node_kind") == "session":
                graph_edges.append(
                    ProtocolEdge(
                        source=root_id,
                        target=node_id,
                        relation="contains",
                        origin="dataset_metadata",
                        provenance_id=f"longmemeval-root:{root_id}:{node_id}",
                        direction="both",
                        evaluation_only=True,
                    )
                )
        nodes.update(graph_nodes)
        edges.extend(graph_edges)
        answer_sessions = set(example.get("answer_session_ids") or [])
        answer_positions = [
            index
            for index, session_id in enumerate(example.get("haystack_session_ids") or [])
            if session_id in answer_sessions
        ]
        if not answer_positions:
            raise ValueError(f"LongMemEval record {example['question_id']} has no answer session")
        evidence_ids = tuple(index_to_id[index] for index in graph_record["answer_node_indices"])
        first_evidence = min(answer_positions)
        last_evidence = max(answer_positions)
        pre_snapshot = (root_id,) + tuple(
            node_id
            for node_id, node in graph_nodes.items()
            if node_id != root_id and int(node["session_position"]) < first_evidence
        )
        post_snapshot = (root_id,) + tuple(
            node_id
            for node_id, node in graph_nodes.items()
            if node_id != root_id and int(node["session_position"]) <= last_evidence
        )
        base_metadata = {
            "question_type": example.get("question_type", ""),
            "question_timestamp": historical.parse_memory_date(example.get("question_date", "")),
            "answer": historical.normalize_text(example.get("answer", "")),
            "answer_session_ids": sorted(answer_sessions),
            "first_evidence_session_position": first_evidence,
            "last_evidence_session_position": last_evidence,
            "source_protocol": "longmemeval_ood_detection_run.py",
        }
        if len(pre_snapshot) > 1:
            records.append(
                make_protocol_query(
                    record_id=f"{example['question_id']}::pre_evidence",
                    query=example["question"],
                    gold_evidence_ids=evidence_ids,
                    snapshot_evidence_ids=pre_snapshot,
                    reference_policy=policy,
                    valid_support_path=False,
                    task_type="memory_qa",
                    metadata={**base_metadata, "snapshot": "pre_evidence", "paired": True},
                )
            )
            groups.append(str(example["question_id"]))
            paired += 1
        records.append(
            make_protocol_query(
                record_id=f"{example['question_id']}::post_evidence",
                query=example["question"],
                gold_evidence_ids=evidence_ids,
                snapshot_evidence_ids=post_snapshot,
                reference_policy=policy,
                valid_support_path=_roots_reach_evidence((root_id,), evidence_ids, post_snapshot, graph_edges, policy),
                task_type="memory_qa",
                metadata={**base_metadata, "snapshot": "post_evidence", "paired": bool(pre_snapshot)},
            )
        )
        groups.append(str(example["question_id"]))
    bundle = DatasetBundle(
        name="longmemeval",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "longmemeval",
            "source_protocol": "longmemeval_ood_detection_run.py",
            "snapshot_rule": "pre: session_position < first gold session; post: through last gold session",
            "paired_queries": paired,
            "unpaired_post_evidence_queries": len(examples) - paired,
            "hard_negative_r": [1, 3],
        },
    )
    return _with_split_metadata(bundle, groups, seed)


def _load_locomo(seed: int, memory_fraction: float, prefix_session: int = 15) -> DatasetBundle:
    del memory_fraction
    import locomo_ood_detection_run as historical

    tasks = historical.selected_tasks("both")
    corpus = historical.load_locomo_task(tasks[0])[1]
    scene_records, scene_to_idx, corpus_to_node = historical.build_scene_records(corpus, "hybrid")
    nodes: dict[str, dict[str, object]] = {}
    edges: list[ProtocolEdge] = []
    index_maps: dict[int, dict[int, str]] = {}
    scene_edges: dict[int, list[ProtocolEdge]] = {}
    for graph_index, graph_record in enumerate(scene_records):
        graph_nodes, graph_edges, index_to_id = _native_graph(graph_record)
        scene_id = str(graph_record["scene_id"])
        root_id = f"{scene_id}::scene_root"
        graph_nodes[root_id] = {
            "id": root_id,
            "node_id": root_id,
            "node_kind": "scene_root",
            "text": "",
            "timestamp": None,
            "evaluation_only": True,
        }
        for node_id, node in graph_nodes.items():
            if node_id != root_id and node.get("node_kind") == "session":
                graph_edges.append(
                    ProtocolEdge(
                        source=root_id,
                        target=node_id,
                        relation="contains",
                        origin="dataset_metadata",
                        provenance_id=f"locomo-root:{root_id}:{node_id}",
                        direction="both",
                        evaluation_only=True,
                    )
                )
        for node in graph_nodes.values():
            text = str(node.get("text", ""))
            node["speaker"] = text.split(":", 1)[0].strip() if ":" in text else ""
        nodes.update(graph_nodes)
        edges.extend(graph_edges)
        index_maps[graph_index] = index_to_id
        scene_edges[graph_index] = graph_edges
    nodes, entity_edges, entity_audit = add_locomo_entity_graph(nodes)
    edges.extend(entity_edges)
    for graph_index, graph_record in enumerate(scene_records):
        scene_id = str(graph_record["scene_id"])
        scene_edges[graph_index].extend(
            edge for edge in entity_edges if edge.source.startswith(f"{scene_id}::")
        )
    official_path = RAW_ROOT / "locomo_official" / "locomo10.json"
    if not official_path.exists():
        raise FileNotFoundError(f"Missing official LoCoMo QA file: {official_path}")
    official = json.loads(official_path.read_text(encoding="utf-8"))
    def qnorm(value: object) -> str:
        text = unicodedata.normalize("NFKC", str(value)).casefold().replace("�", " ")
        return " ".join(re.findall(r"[a-z0-9]+", text))
    official_by_scene = {f"scene_{i}": [dict(q) for q in item.get("qa", [])] for i, item in enumerate(official)}
    def answer_for(scene_id: str, question: str) -> tuple[str, object]:
        candidates = official_by_scene.get(scene_id, [])
        exact = [q for q in candidates if qnorm(q.get("question", "")) == qnorm(question)]
        if not exact:
            qt = set(qnorm(question).split()); scored = []
            for q in candidates:
                tt = set(qnorm(q.get("question", "")).split())
                overlap = len(qt & tt) / max(len(qt | tt), 1)
                if overlap >= 0.55: scored.append((overlap, q))
            if scored:
                best = max(x[0] for x in scored); exact = [q for score, q in scored if score == best]
        answers = {str(q.get("answer") or q.get("adversarial_answer") or "").strip() for q in exact}; answers.discard("")
        if len(answers) != 1:
            raise ValueError(f"LoCoMo official QA answer missing/ambiguous for {scene_id}: {question!r}")
        return next(iter(answers)), exact[0].get("category", "")

    records: list[ProtocolQuery] = []
    groups: list[str] = []
    policy = _reference_policy("locomo")
    for task in tasks:
        queries, _, qrels = historical.load_locomo_task(task)
        rel = historical.qrel_map(qrels)
        for row in queries:
            raw_query_id = str(row["id"])
            scene_id = historical.parse_query_scene(raw_query_id)
            graph_index = scene_to_idx[scene_id]
            evidence_corpus_ids = sorted(set(rel.get(raw_query_id, [])))
            if not evidence_corpus_ids:
                raise ValueError(f"LoCoMo query {task}::{raw_query_id} has no positive qrels")
            evidence_node_ids = []
            invalid_qrel_ids = []
            for corpus_id in evidence_corpus_ids:
                mapped = corpus_to_node.get(corpus_id)
                if mapped is not None:
                    evidence_node_ids.append(index_maps[graph_index][mapped[1]])
                    continue
                _, session_position, _ = historical.parse_turn_id(corpus_id)
                session_nodes = [
                    node_id
                    for node_id, node in nodes.items()
                    if node_id.startswith(f"{scene_id}::")
                    and int(node.get("session_position", -1)) == session_position
                    and node.get("node_kind") == "session"
                ]
                if not session_nodes:
                    raise ValueError(f"LoCoMo qrel {task}::{raw_query_id} cannot be mapped: {corpus_id}")
                evidence_node_ids.append(sorted(session_nodes)[0])
                invalid_qrel_ids.append(corpus_id)
            evidence_ids = tuple(sorted(set(evidence_node_ids)))
            snapshot_ids = tuple(
                node_id
                for node_id, node in nodes.items()
                if str(node_id).startswith(f"{scene_id}::")
                and (
                    node.get("node_kind") == "scene_root"
                    or int(node["session_position"]) <= prefix_session
                )
            )
            evidence_sessions = [historical.parse_turn_id(corpus_id)[1] for corpus_id in evidence_corpus_ids]
            in_snapshot = set(evidence_ids).issubset(snapshot_ids)
            valid_path = in_snapshot and _roots_reach_evidence(
                (f"{scene_id}::scene_root",), evidence_ids, snapshot_ids, scene_edges[graph_index], policy
            )
            answer, category = answer_for(scene_id, row["text"])
            records.append(
                make_protocol_query(
                    record_id=f"{task}::{raw_query_id}",
                    query=row["text"],
                    gold_evidence_ids=evidence_ids,
                    snapshot_evidence_ids=snapshot_ids,
                    reference_policy=policy,
                    valid_support_path=valid_path,
                    task_type="memory_qa",
                    metadata={
                        "task": task,
                        "scene_id": scene_id,
                        "prefix_session": prefix_session,
                        "evidence_corpus_ids": evidence_corpus_ids,
                        "evidence_sessions": evidence_sessions,
                        "invalid_qrel_corpus_ids": invalid_qrel_ids,
                        "answer": answer,
                        "question_category": category,
                        "answer_source": "LoCoMo official locomo10.json",
                        "source_protocol": "locomo_ood_detection_run.py",
                    },
                )
            )
            groups.append(scene_id)
    bundle = DatasetBundle(
        name="locomo",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "locomo",
            "prefix_session": prefix_session,
            "source_protocol": "locomo_ood_detection_run.py",
            "entity_graph": entity_audit,
        },
    )
    return _with_split_metadata(bundle, groups, seed)


def _support_connected(
    evidence_ids: Iterable[str], snapshot_ids: Iterable[str], edges: Iterable[ProtocolEdge], max_hops: int = 2
) -> bool:
    evidence = tuple(sorted(set(evidence_ids)))
    snapshot = set(snapshot_ids)
    if not set(evidence).issubset(snapshot):
        return False
    if len(evidence) <= 1:
        return True
    policy = ReferencePolicy(("containment", "source", "temporal", "entity", "factual"), direction="both", max_hops=max_hops)
    support = [edge for edge in graph_view_edges(edges, GraphView.VERIFIED_SUPPORT) if edge.source in snapshot and edge.target in snapshot]
    reached = reachable_nodes([evidence[0]], support, policy)
    return set(evidence).issubset(reached)


def _roots_reach_evidence(
    root_ids: Iterable[str],
    evidence_ids: Iterable[str],
    snapshot_ids: Iterable[str],
    edges: Iterable[ProtocolEdge],
    policy: ReferencePolicy,
) -> bool:
    roots = tuple(sorted(set(root_ids)))
    evidence = set(evidence_ids)
    snapshot = set(snapshot_ids)
    if not roots or not set(roots).issubset(snapshot) or not evidence.issubset(snapshot):
        return False
    support = [
        edge
        for edge in graph_view_edges(edges, GraphView.VERIFIED_SUPPORT)
        if edge.source in snapshot and edge.target in snapshot
    ]
    return evidence.issubset(reachable_nodes(roots, support, policy))


def _load_multihoprag(seed: int, memory_fraction: float) -> DatasetBundle:
    import multihoprag_ood_acquisition_run as historical

    corpus = historical.load_corpus()
    corpus_by_title = {row["title"]: row for row in corpus}
    query_time = max(row["published_at"] for row in corpus) + historical.timedelta(days=1)
    queries, skipped_null, raw_queries = historical.load_queries(corpus_by_title, query_time)
    memory_docs, _ = historical.split_memory_by_time(corpus, memory_fraction)
    graph_record = historical.build_article_graph(corpus, "multihoprag_full")
    nodes, edges, _ = _native_graph(graph_record)
    title_to_id = {str(node["title"]): node_id for node_id, node in nodes.items()}
    memory_ids = {title_to_id[row["title"]] for row in memory_docs}
    policy = _reference_policy("multihoprag")
    records: list[ProtocolQuery] = []
    groups: list[str] = []
    for row in queries:
        evidence_ids = tuple(title_to_id[title] for title in row["evidence_titles"])
        valid_path = _support_connected(evidence_ids, memory_ids, edges, max_hops=2)
        records.append(
            make_protocol_query(
                record_id=row["question_id"],
                query=row["question"],
                gold_evidence_ids=evidence_ids,
                snapshot_evidence_ids=memory_ids,
                reference_policy=policy,
                valid_support_path=valid_path,
                task_type="qa",
                metadata={
                    "answer": row["answer"],
                    "question_timestamp": query_time,
                    "question_type": row["question_type"],
                    "evidence_titles": row["evidence_titles"],
                    "evidence_facts": row["evidence_facts"],
                    "source_protocol": "multihoprag_ood_acquisition_run.py",
                },
            )
        )
        groups.append(row["question_id"])
    bundle = DatasetBundle(
        name="multihoprag",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "multihoprag",
            "memory_fraction": memory_fraction,
            "memory_node_ids": sorted(memory_ids),
            "memory_cutoff": max(row["published_at"] for row in memory_docs).isoformat(),
            "skipped_null_queries_without_evidence": skipped_null,
            "raw_queries": raw_queries,
            "source_protocol": "multihoprag_ood_acquisition_run.py",
        },
    )
    return _with_split_metadata(bundle, groups, seed)


def _load_fever(seed: int, memory_fraction: float, memory_page_budget: int = 10000) -> DatasetBundle:
    del memory_fraction
    import fever_external_acquisition_run as historical

    train_claims = historical.load_claims(historical.TRAIN_PATH)
    claims = historical.load_claims(historical.DEV_PATH)
    memory_pages, _ = historical.select_memory_pages(train_claims, memory_page_budget)
    cache_stem = f"fever_candidates_mem{memory_page_budget}_full_page50_maxdf30000"
    candidate_path = historical.PROCESSED_DIR / f"{cache_stem}.jsonl"
    page_path = historical.PROCESSED_DIR / f"{cache_stem}_pages.jsonl"
    if not candidate_path.exists() or not page_path.exists():
        raise FileNotFoundError(
            f"Missing full FEVER candidate cache: {candidate_path} / {page_path}"
        )
    candidate_rows = list(historical.read_jsonl(candidate_path))
    candidate_by_id = {str(row["id"]): row for row in candidate_rows}
    if len(candidate_by_id) != len(claims):
        raise ValueError(
            f"FEVER candidate cache has {len(candidate_by_id)} unique claims; expected {len(claims)}"
        )
    candidate_memory_pages = {
        str(page_id)
        for row in candidate_rows
        for page_id, _ in row["memory_pages"]
    }
    gold_pages = {page_id for claim in claims for page_id in claim["gold_pages"]}
    required_pages = candidate_memory_pages | gold_pages
    page_store = historical.load_page_store(page_path)
    supplemental_path = historical.PROCESSED_DIR / f"fever_protocol_missing_gold_mem{memory_page_budget}.jsonl"
    if supplemental_path.exists():
        page_store.update(historical.load_page_store(supplemental_path))
    normalized_store = {unicodedata.normalize("NFC", page_id): page_id for page_id in page_store}
    missing_pages = {
        page_id
        for page_id in required_pages
        if unicodedata.normalize("NFC", page_id) not in normalized_store
    }
    if missing_pages:
        normalized_missing = {unicodedata.normalize("NFC", page_id) for page_id in missing_pages}
        normalized_path = historical.PROCESSED_DIR / f"fever_protocol_missing_gold_mem{memory_page_budget}_nfc.jsonl"
        historical.extract_selected_pages(normalized_missing, normalized_path, rebuild=False)
        page_store.update(historical.load_page_store(normalized_path))
        normalized_store = {unicodedata.normalize("NFC", page_id): page_id for page_id in page_store}
    missing_pages = sorted(
        page_id
        for page_id in required_pages
        if unicodedata.normalize("NFC", page_id) not in normalized_store
    )
    if missing_pages:
        raise ValueError(f"FEVER protocol page store is missing {len(missing_pages)} required pages")
    page_alias = {
        page_id: normalized_store[unicodedata.normalize("NFC", page_id)]
        for page_id in required_pages
    }

    nodes: dict[str, dict[str, object]] = {}
    edges: list[ProtocolEdge] = []
    root_id = "fever::corpus_root"
    nodes[root_id] = {
        "id": root_id,
        "node_id": root_id,
        "node_kind": "corpus_root",
        "text": "",
        "timestamp": None,
        "evaluation_only": True,
    }
    ordered_required_pages = sorted(required_pages)
    for page_position, page_id in enumerate(ordered_required_pages, 1):
        page = page_store[page_alias[page_id]]
        page_node = f"fever-page::{page_id}"
        nodes[page_node] = {
            "id": page_node,
            "node_id": page_node,
            "title": page_id,
            "text": historical.title_text(page_id),
            "node_kind": "page",
            "timestamp": None,
        }
        edges.append(
            ProtocolEdge(
                source=root_id,
                target=page_node,
                relation="contains",
                origin="dataset_metadata",
                provenance_id=f"fever-root:{page_id}",
                direction="both",
                evaluation_only=True,
            )
        )
        for sentence in historical.parse_sentences(page):
            sentence_id = int(sentence["sentence_id"])
            sentence_node = f"fever-sentence::{page_id}::{sentence_id}"
            nodes[sentence_node] = {
                "id": sentence_node,
                "node_id": sentence_node,
                "title": page_id,
                "sentence_id": sentence_id,
                "text": sentence["text"],
                "node_kind": "sentence",
                "timestamp": None,
            }
            edges.append(
                ProtocolEdge(
                    source=page_node,
                    target=sentence_node,
                    relation="document_sentence",
                    origin="dataset_metadata",
                    provenance_id=f"fever:{page_id}:{sentence_id}",
                    direction="both",
                )
            )
        if page_position % 5000 == 0 or page_position == len(ordered_required_pages):
            print(
                f"  fever protocol pages {page_position}/{len(ordered_required_pages)} "
                f"nodes={len(nodes)} edges={len(edges)}",
                flush=True,
            )
    snapshot_ids = {
        node_id
        for node_id, node in nodes.items()
        if not node.get("evaluation_only", False) and str(node.get("title", "")) in memory_pages
    }
    reference_snapshot_ids = snapshot_ids | {root_id}
    policy = _reference_policy("fever")
    reference_support_edges = [
        edge
        for edge in graph_view_edges(edges, GraphView.VERIFIED_SUPPORT)
        if edge.source in reference_snapshot_ids and edge.target in reference_snapshot_ids
    ]
    reference_reached = reachable_nodes((root_id,), reference_support_edges, policy)
    records: list[ProtocolQuery] = []
    groups: list[str] = []
    for claim_position, claim in enumerate(claims, 1):
        candidate_row = candidate_by_id.get(str(claim["id"]))
        if candidate_row is None:
            raise ValueError(f"FEVER claim {claim['id']} is missing from the full candidate cache")
        retrieved_memory_pages = tuple(str(page_id) for page_id, _ in candidate_row["memory_pages"])
        groups_as_ids = [
            tuple(f"fever-sentence::{page_id}::{sentence_id}" for page_id, sentence_id in group)
            for group in claim["gold_groups"]
        ]
        complete = [group for group in groups_as_ids if set(group).issubset(snapshot_ids)]
        chosen = min(complete or groups_as_ids, key=lambda group: (len(group), group))
        missing_evidence = sorted(set(chosen) - set(nodes))
        if missing_evidence:
            raise ValueError(f"FEVER claim {claim['id']} has missing gold sentence nodes: {missing_evidence[:5]}")
        valid_path = bool(complete) and set(chosen).issubset(reference_reached)
        records.append(
            make_protocol_query(
                record_id=str(claim["id"]),
                query=claim["claim"],
                gold_evidence_ids=chosen,
                snapshot_evidence_ids=set(chosen) & snapshot_ids,
                reference_policy=policy,
                valid_support_path=valid_path,
                task_type="fact_verification",
                metadata={
                    "fever_label": claim["label"],
                    "gold_groups": claim["gold_groups"],
                    "gold_pages": claim["gold_pages"],
                    "retrieved_memory_pages": retrieved_memory_pages,
                    "snapshot_evidence_representation": "gold intersection; full memory snapshot is bundle metadata",
                    "source_protocol": "fever_external_acquisition_run.py",
                },
            )
        )
        groups.append(str(claim["id"]))
        if claim_position % 5000 == 0 or claim_position == len(claims):
            print(f"  fever protocol claims {claim_position}/{len(claims)}", flush=True)
    bundle = DatasetBundle(
        name="fever",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "fever",
            "memory_page_budget": memory_page_budget,
            "memory_node_ids": sorted(snapshot_ids),
            "memory_page_ids": sorted(memory_pages),
            "candidate_cache": str(candidate_path.relative_to(ROOT)),
            "reference_root_id": root_id,
            "page_store": str(page_path.relative_to(ROOT)),
            "source_protocol": "fever_external_acquisition_run.py",
            "evidence_unit": "page and sentence",
        },
    )
    return _with_split_metadata(bundle, groups, seed)


def _load_scifact(seed: int, memory_fraction: float) -> DatasetBundle:
    data_root = RAW_ROOT / "SciFact" / "data"
    corpus_path = data_root / "corpus.jsonl"
    train_path = data_root / "claims_train.jsonl"
    dev_path = data_root / "claims_dev.jsonl"
    for path in (corpus_path, train_path, dev_path):
        if not path.exists():
            raise FileNotFoundError(path)

    corpus = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_claims = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_claims = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not corpus or not train_claims or not dev_claims:
        raise ValueError("SciFact official corpus/train/dev files must all be non-empty")

    train_order = sorted(
        train_claims,
        key=lambda claim: hashlib.blake2b(
            f"{seed}:{claim['id']}".encode("utf-8"), digest_size=16
        ).digest(),
    )
    train_cut = int(len(train_order) * (2.0 / 3.0))
    if train_cut <= 0 or train_cut >= len(train_order):
        raise ValueError("SciFact deterministic train/validation split is empty")
    train_part = train_order[:train_cut]
    validation_part = train_order[train_cut:]
    memory_doc_candidates = {
        str(doc_id)
        for claim in train_part
        for doc_id in (claim.get("cited_doc_ids") or [])
    }
    memory_doc_ids = _stable_memory_ids(memory_doc_candidates, memory_fraction, seed)
    if not memory_doc_ids:
        raise ValueError("SciFact deterministic memory selection produced no cited documents")
    corpus_by_id = {str(doc["doc_id"]): doc for doc in corpus}
    missing_memory_docs = sorted(memory_doc_ids - set(corpus_by_id))
    if missing_memory_docs:
        raise ValueError(f"SciFact cited memory docs missing from corpus: {missing_memory_docs[:5]}")

    nodes: dict[str, dict[str, object]] = {}
    edges: list[ProtocolEdge] = []
    root_id = "scifact::corpus_root"
    nodes[root_id] = {
        "id": root_id,
        "node_id": root_id,
        "node_kind": "corpus_root",
        "text": "",
        "timestamp": None,
        "evaluation_only": True,
    }
    for doc in sorted(corpus, key=lambda item: str(item["doc_id"])):
        doc_id = str(doc["doc_id"])
        doc_node = f"scifact-doc::{doc_id}"
        nodes[doc_node] = {
            "id": doc_node,
            "node_id": doc_node,
            "title": str(doc.get("title", "")),
            "text": " ".join(str(sentence) for sentence in doc.get("abstract", [])),
            "doc_id": doc_id,
            "node_kind": "document",
            "structured": bool(doc.get("structured", False)),
            "timestamp": None,
        }
        edges.append(
            ProtocolEdge(
                source=root_id,
                target=doc_node,
                relation="contains",
                origin="dataset_metadata",
                provenance_id=f"scifact-root:{doc_id}",
                direction="both",
                evaluation_only=True,
            )
        )
        for sentence_id, sentence in enumerate(doc.get("abstract", [])):
            sentence_node = f"scifact-sentence::{doc_id}::{sentence_id}"
            nodes[sentence_node] = {
                "id": sentence_node,
                "node_id": sentence_node,
                "title": str(doc.get("title", "")),
                "doc_id": doc_id,
                "sentence_id": sentence_id,
                "text": str(sentence),
                "node_kind": "sentence",
                "timestamp": None,
            }
            edges.append(
                ProtocolEdge(
                    source=doc_node,
                    target=sentence_node,
                    relation="document_sentence",
                    origin="dataset_metadata",
                    provenance_id=f"scifact:{doc_id}:{sentence_id}",
                    direction="both",
                )
            )

    memory_node_ids = {
        node_id
        for node_id, node in nodes.items()
        if not node.get("evaluation_only", False)
        and str(node.get("doc_id", "")) in memory_doc_ids
    }
    policy = _reference_policy("scifact")
    records: list[ProtocolQuery] = []
    split_names: list[str] = []
    evidence_unavailable: list[dict[str, object]] = []
    for claim, split_name in [*( (claim, "train") for claim in train_part), *( (claim, "validation") for claim in validation_part), *( (claim, "test") for claim in dev_claims)]:
        evidence_groups = []
        for doc_id, rationales in (claim.get("evidence") or {}).items():
            for rationale in rationales:
                evidence_groups.append(
                    tuple(f"scifact-sentence::{doc_id}::{int(sentence_id)}" for sentence_id in rationale["sentences"])
                )
        if not evidence_groups:
            evidence_unavailable.append(
                {
                    "claim_id": str(claim["id"]),
                    "split": split_name,
                    "cited_doc_ids": sorted(str(doc_id) for doc_id in (claim.get("cited_doc_ids") or [])),
                }
            )
            continue
        chosen = min(evidence_groups, key=lambda group: (len(group), group))
        missing = sorted(set(chosen) - set(nodes))
        if missing:
            raise ValueError(f"SciFact claim {claim['id']} has missing rationale sentences: {missing[:5]}")
        records.append(
            make_protocol_query(
                record_id=str(claim["id"]),
                query=str(claim["claim"]),
                gold_evidence_ids=chosen,
                snapshot_evidence_ids=set(chosen) & memory_node_ids,
                reference_policy=policy,
                valid_support_path=set(chosen).issubset(memory_node_ids),
                task_type="fact_verification",
                metadata={
                    "scifact_label": sorted({str(item["label"]) for values in (claim.get("evidence") or {}).values() for item in values}),
                    "gold_doc_ids": sorted(str(doc_id) for doc_id in (claim.get("evidence") or {})),
                    "cited_doc_ids": sorted(str(doc_id) for doc_id in (claim.get("cited_doc_ids") or [])),
                    "split_source": split_name,
                    "source_protocol": "SciFact official data schema",
                    "structural_ood_definition": "N/A: deterministic document-sentence containment",
                    "evidence_available": True,
                },
            )
        )
        split_names.append(split_name)
    bundle = DatasetBundle(
        name="scifact",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "scifact",
            "source_protocol": "SciFact official data",
            "memory_node_ids": sorted(memory_node_ids),
            "memory_doc_ids": sorted(memory_doc_ids),
            "memory_fraction": memory_fraction,
            "corpus_doc_count": len(corpus),
            "corpus_sentence_count": sum(len(doc.get("abstract", [])) for doc in corpus),
            "structural_ood_count": 0,
            "split_source": "official train deterministic claim-id split plus official dev held-out test",
            "split_indices": {
                "train": [index for index, name in enumerate(split_names) if name == "train"],
                "validation": [index for index, name in enumerate(split_names) if name == "validation"],
                "test": [index for index, name in enumerate(split_names) if name == "test"],
            },
            "evidence_unavailable_count": len(evidence_unavailable),
            "evidence_unavailable_by_split": {
                split: sum(1 for item in evidence_unavailable if item["split"] == split)
                for split in ("train", "validation", "test")
            },
            "evidence_unavailable_claims": evidence_unavailable,
            "evidence_unavailable_policy": "retain in audit metadata; exclude from ProtocolQuery detection and gold-evidence metrics",
        },
    )
    bundle.metadata["split_record_ids"] = {
        name: [bundle.records[index].record_id for index in indices]
        for name, indices in bundle.metadata["split_indices"].items()
    }
    bundle.metadata["audit"] = bundle.audit()
    return bundle


def _load_multifc(seed: int, memory_fraction: float) -> DatasetBundle:
    """Load the original MultiFC public data with real search snippets.

    The official train split supplies the memory snapshot. The dev split is
    used for validation; the official test split is loaded when requested.
    Evidence IDs are source URLs from the released
    top-10 Google snippets; no label-derived OOD proxy is introduced.
    """
    root = RAW_ROOT / "MultiFC" / "original" / "multi_fc_publicdata"
    train_path = root / "train.tsv"
    dev_path = root / "dev.tsv"
    snippet_dir = root / "snippets"
    for path in (train_path, dev_path, snippet_dir):
        if not path.exists():
            raise FileNotFoundError(
                f"MultiFC original public data is required at {path}; refusing fallback"
            )

    def read_claims(path: Path) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if not row or not row[0].strip():
                    continue
                if len(row) < 3:
                    raise ValueError(f"Malformed MultiFC row in {path}: {row[:3]}")
                rows.append({"claim_id": row[0].strip(), "claim": row[1], "label": row[2]})
        if not rows:
            raise ValueError(f"MultiFC official file is empty: {path}")
        return rows

    def read_snippets(claim_id: str) -> list[dict[str, str]]:
        path = snippet_dir / claim_id
        if not path.exists():
            raise ValueError(f"MultiFC claim {claim_id} has no released snippets file")
        snippets: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) < 4:
                    continue
                url = row[3].strip()
                if not url:
                    continue
                parsed = urlparse(url)
                if not parsed.scheme or not parsed.netloc:
                    # A small number of released TSV rows contain a wrapped URL
                    # continuation.  Ignore that malformed snippet explicitly;
                    # the claim remains usable when other released URLs exist.
                    continue
                snippets.append({"rank": row[0].strip(), "title": row[1], "snippet": row[2], "url": url})
        return snippets

    train_claims = read_claims(train_path)
    dev_claims = read_claims(dev_path)
    # Test evaluation is opt-in so that archived validation experiments keep
    # exactly the same input bundle and memory construction.
    test_claims: list[dict[str, str]] = []
    if os.environ.get("GARDEN_MULTIFC_TEST") == "1":
        test_text = (root / "test.tsv").read_text(encoding="utf-8")
        raw_records = [record for record in re.split(r"(?m)(?=^[a-z]{4}-\d+\t)", test_text) if record.strip()]
        reference = RAW_ROOT / "MultiFC" / "codalab" / "reference_multi_fc.zip"
        with zipfile.ZipFile(reference) as archive:
            fact_labels = archive.read("test.solution").decode("utf-8").splitlines()
        if len(raw_records) != len(fact_labels):
            raise ValueError("MultiFC test records and released fact labels differ in length")
        for record, label in zip(raw_records, fact_labels):
            fields = record.rstrip("\r\n").split("\t")
            if len(fields) != 12:
                raise ValueError(f"Malformed MultiFC test claim: {fields[0]}")
            parsed = next(csv.reader(io.StringIO(record), delimiter="\t"))
            # A handful of the released claims have unmatched quotes. Their
            # physical record boundaries and tab-separated fields remain valid.
            claim = parsed[1] if len(parsed) == 12 else fields[1]
            test_claims.append({"claim_id": fields[0].strip(), "claim": claim, "label": label})
    missing_by_split = {
        "train": set(pickle.loads((root / "train_missingSnippets.pkl").read_bytes())),
        "dev": set(pickle.loads((root / "dev_missingSnippets.pkl").read_bytes())),
    }
    if test_claims:
        missing_by_split["test"] = {row["claim_id"] for row in test_claims if not (snippet_dir / row["claim_id"]).exists()}
        test_claims = [row for row in test_claims if row["claim_id"] not in missing_by_split["test"]]
    train_claims = [row for row in train_claims if row["claim_id"] not in missing_by_split["train"]]
    dev_claims = [row for row in dev_claims if row["claim_id"] not in missing_by_split["dev"]]
    empty_snippet_ids = {
        split: {row["claim_id"] for row in claims if not read_snippets(row["claim_id"])}
        for split, claims in (("train", train_claims), ("dev", dev_claims), ("test", test_claims))
    }
    train_claims = [row for row in train_claims if row["claim_id"] not in empty_snippet_ids["train"]]
    dev_claims = [row for row in dev_claims if row["claim_id"] not in empty_snippet_ids["dev"]]
    missing_by_split["train"].update(empty_snippet_ids["train"])
    missing_by_split["dev"].update(empty_snippet_ids["dev"])
    if test_claims:
        test_claims = [row for row in test_claims if row["claim_id"] not in empty_snippet_ids["test"]]
        missing_by_split["test"].update(empty_snippet_ids["test"])
    train_ids = {row["claim_id"] for row in train_claims}
    dev_ids = {row["claim_id"] for row in dev_claims}
    if train_ids & dev_ids:
        raise ValueError("MultiFC official train/dev claim IDs overlap")
    test_ids = {row["claim_id"] for row in test_claims}
    if len(test_ids) != len(test_claims) or test_ids & (train_ids | dev_ids):
        raise ValueError("MultiFC test claim IDs are duplicated or overlap train/dev")

    nodes: dict[str, dict[str, object]] = {}
    edges: list[ProtocolEdge] = []
    root_id = "multifc::train_memory_root"
    nodes[root_id] = {
        "id": root_id,
        "node_id": root_id,
        "node_kind": "corpus_root",
        "text": "",
        "timestamp": None,
        "evaluation_only": True,
    }
    claim_snippets: dict[str, list[dict[str, str]]] = {}
    train_urls: set[str] = set()
    all_claims = train_claims + dev_claims + test_claims
    for position, claim in enumerate(all_claims, 1):
        snippets = read_snippets(claim["claim_id"])
        claim_snippets[claim["claim_id"]] = snippets
        for snippet in snippets:
            url = snippet["url"]
            if url not in nodes:
                node_id = f"multifc-source::{hashlib.blake2b(url.encode('utf-8'), digest_size=12).hexdigest()}"
                nodes[url] = {
                    "id": url,
                    "node_id": url,
                    "title": snippet["title"],
                    "text": f"{snippet['title']} {snippet['snippet']}",
                    "source_url": url,
                    "source_domain": urlparse(url).netloc.lower(),
                    "node_kind": "evidence_source",
                    "timestamp": None,
                    "stable_node_id": node_id,
                }
            if claim["claim_id"] in train_ids:
                train_urls.add(url)
        if position % 5000 == 0 or position == len(all_claims):
            print(f"  MultiFC snippets {position}/{len(all_claims)}", flush=True)

    memory_urls = _stable_memory_ids(train_urls, memory_fraction, seed)
    memory_claim_ids: set[str] = set()
    for claim in train_claims:
        claim_node = f"multifc-claim::{claim['claim_id']}"
        available_sources = [
            snippet["url"]
            for snippet in claim_snippets[claim["claim_id"]]
            if snippet["url"] in memory_urls
        ]
        if not available_sources:
            continue
        nodes[claim_node] = {
            "id": claim_node,
            "node_id": claim_node,
            "title": claim["claim_id"],
            "text": claim["claim"],
            "node_kind": "fact_claim",
            "timestamp": None,
        }
        memory_claim_ids.add(claim_node)
        for rank, url in enumerate(available_sources, 1):
            edges.append(
                ProtocolEdge(
                    source=claim_node,
                    target=url,
                    relation="evidence_source",
                    origin="dataset_metadata",
                    provenance_id=f"multifc-evidence:{claim['claim_id']}:{rank}:{url}",
                    direction="both",
                )
            )
    for url in sorted(memory_urls):
        edges.append(
            ProtocolEdge(
                source=root_id,
                target=url,
                relation="contains",
                origin="dataset_metadata",
                provenance_id=f"multifc-root:{url}",
                direction="both",
            )
        )
    policy = _reference_policy("multifc")
    records: list[ProtocolQuery] = []
    split_indices: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for split_name, claims in (("train", train_claims), ("validation", dev_claims), ("test", test_claims)):
        for claim in claims:
            snippets = claim_snippets[claim["claim_id"]]
            # MultiFC releases ranked search results rather than gold sentence
            # annotations.  Use the highest-ranked usable source as the
            # protocol evidence unit and retain all snippets in metadata.
            evidence_ids = (snippets[0]["url"],)
            snapshot_ids = tuple(url for url in evidence_ids if url in memory_urls)
            valid_path = bool(evidence_ids) and set(evidence_ids).issubset(memory_urls)
            records.append(
                make_protocol_query(
                    record_id=claim["claim_id"],
                    query=claim["claim"],
                    gold_evidence_ids=evidence_ids,
                    snapshot_evidence_ids=snapshot_ids,
                    reference_policy=policy,
                    valid_support_path=valid_path,
                    task_type="fact_verification",
                    metadata={
                        "multifc_label": claim["label"],
                        "official_split": {"train": "train", "validation": "dev", "test": "test"}[split_name],
                        "snippet_count": len(snippets),
                        "source_domains": sorted({urlparse(url).netloc.lower() for url in evidence_ids}),
                        "source_protocol": "MultiFC original public data; top-10 Google snippets",
                    },
                )
            )
            split_indices[split_name].append(len(records) - 1)
    bundle = DatasetBundle(
        name="multifc",
        records=records,
        nodes=nodes,
        edges=edges,
        metadata={
            "dataset": "multifc",
            "source_protocol": "MultiFC original public data",
            "memory_node_ids": sorted(memory_urls | memory_claim_ids),
            "memory_source_url_count": len(memory_urls),
            "memory_claim_node_count": len(memory_claim_ids),
            "train_claim_count": len(train_claims),
            "dev_claim_count": len(dev_claims),
            "snippet_file_count": len(claim_snippets),
            "missing_snippets_by_split": {name: sorted(values) for name, values in missing_by_split.items()},
            "missing_snippet_count": sum(len(values) for values in missing_by_split.values()),
            "split_source": "official MultiFC train memory plus official dev held-out evaluation",
            "split_indices": split_indices,
            "evidence_unit": "released Google search result source URL",
        },
    )
    bundle.metadata["split_record_ids"] = {
        name: [bundle.records[index].record_id for index in indices]
        for name, indices in split_indices.items()
    }
    bundle.metadata["audit"] = bundle.audit()
    return bundle


def _attach_records(
    *,
    name: str,
    rows: list[dict[str, object]],
    nodes: Mapping[str, Mapping[str, object]],
    edges: list[ProtocolEdge],
    seed: int,
    memory_fraction: float,
) -> DatasetBundle:
    memory_ids = _stable_memory_ids(nodes, memory_fraction, seed)
    policy = _reference_policy(name)
    support_edges = graph_view_edges(edges, GraphView.VERIFIED_SUPPORT)
    adjacency: dict[str, list[str]] = defaultdict(list)
    allowed_families = set(policy.allowed_families)
    for edge in support_edges:
        if edge.source not in memory_ids or edge.target not in memory_ids:
            continue
        if edge.resolved_family() not in allowed_families:
            continue
        adjacency[edge.source].append(edge.target)
        if policy.direction in {"reverse", "both"} or edge.direction == "both":
            adjacency[edge.target].append(edge.source)

    def path_reaches(start: str, targets: set[str]) -> bool:
        if start in targets:
            return True
        visited = {start}
        frontier = [start]
        for _ in range(policy.max_hops):
            next_frontier = []
            for node in frontier:
                for neighbor in adjacency.get(node, []):
                    if neighbor in targets:
                        return True
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return False

    records: list[ProtocolQuery] = []
    for row in rows:
        evidence_ids = tuple(sorted({str(item) for item in row["gold_evidence_ids"] if str(item)}))
        snapshot_ids = tuple(sorted(set(evidence_ids) & memory_ids))
        if not evidence_ids:
            raise ValueError(f"{name} row {row['record_id']} has no gold evidence")
        if set(evidence_ids) <= memory_ids:
            if len(evidence_ids) == 1:
                valid_path = True
            else:
                targets = set(evidence_ids[1:])
                valid_path = all(path_reaches(evidence_ids[0], {target}) for target in targets)
        else:
            valid_path = False
        records.append(
            make_protocol_query(
                record_id=str(row["record_id"]),
                query=str(row["query"]),
                gold_evidence_ids=evidence_ids,
                snapshot_evidence_ids=snapshot_ids,
                reference_policy=policy,
                valid_support_path=valid_path,
                joint_ood=bool(row.get("joint_ood", False)),
                task_type=str(row.get("task_type", "qa")),
                metadata={
                    key: value
                    for key, value in row.items()
                    if key not in {"record_id", "query", "gold_evidence_ids", "joint_ood", "task_type"}
                },
            )
        )
    metadata = {
        "dataset": name,
        "seed": seed,
        "memory_fraction": memory_fraction,
        "memory_node_count": len(memory_ids),
        "memory_node_ids": sorted(memory_ids),
        "total_node_count": len(nodes),
        "graph_views": [view.value for view in GraphView],
    }
    bundle = DatasetBundle(name=name, records=records, nodes=dict(nodes), edges=edges, metadata=metadata)
    return _with_stratified_split_metadata(bundle, seed)


def _load_hotpot(seed: int, memory_fraction: float) -> DatasetBundle:
    path = RAW_ROOT / "hotpotqa" / "hotpot_dev_distractor_v1.json"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    for item in raw:
        context = item.get("context") or []
        for title, sentences in context:
            text = " ".join(str(sentence) for sentence in sentences if str(sentence).strip())
            if title not in documents or len(text) > len(documents[title]):
                documents[title] = f"{title}. {text}"
        support_titles = sorted({str(title) for title, _ in item.get("supporting_facts", [])})
        if not support_titles or not set(support_titles).issubset(documents):
            continue
        rows.append(
            {
                "record_id": item.get("_id"),
                "query": item.get("question", ""),
                "gold_evidence_ids": support_titles,
                "task_type": "qa",
                "answer": item.get("answer", ""),
                "question_type": item.get("type", ""),
                "level": item.get("level", ""),
            }
        )
    nodes = _node_map(documents)
    edges = _build_entity_edges(nodes) + _build_keyword_edges(nodes)
    return _attach_records(name="hotpotqa", rows=rows, nodes=nodes, edges=edges, seed=seed, memory_fraction=memory_fraction)


def _load_2wiki(seed: int, memory_fraction: float) -> DatasetBundle:
    path = RAW_ROOT / "2wikimultihop" / "dev.json"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    for item in raw:
        context = item.get("context") or []
        for title, sentences in context:
            text = " ".join(str(sentence) for sentence in sentences if str(sentence).strip())
            if title not in documents or len(text) > len(documents[title]):
                documents[title] = f"{title}. {text}"
        support_titles = sorted({str(title) for title, _ in item.get("supporting_facts", [])})
        if not support_titles or not set(support_titles).issubset(documents):
            continue
        rows.append(
            {
                "record_id": item.get("_id"),
                "query": item.get("question", ""),
                "gold_evidence_ids": support_titles,
                "task_type": "qa",
                "answer": item.get("answer", ""),
                "question_type": item.get("type", ""),
                "evidence_triples": item.get("evidences") or [],
            }
        )
    nodes = _node_map(documents)
    edges = _build_entity_edges(nodes) + _build_keyword_edges(nodes)
    return _attach_records(name="2wikimultihopqa", rows=rows, nodes=nodes, edges=edges, seed=seed, memory_fraction=memory_fraction)


def _load_musique(seed: int, memory_fraction: float) -> DatasetBundle:
    path = RAW_ROOT / "musique" / "musique_ans_v1.0_dev.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    documents: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            paragraphs = item.get("paragraphs") or []
            support_titles = sorted({str(p["title"]) for p in paragraphs if p.get("is_supporting")})
            if not support_titles:
                continue
            for paragraph in paragraphs:
                title = str(paragraph["title"])
                text = str(paragraph.get("paragraph_text", ""))
                if title not in documents or len(text) > len(documents[title]):
                    documents[title] = f"{title}. {text}"
            rows.append(
                {
                    "record_id": item.get("id"),
                    "query": item.get("question", ""),
                    "gold_evidence_ids": support_titles,
                    "task_type": "qa",
                    "answer": item.get("answer", ""),
                    "answerable": item.get("answerable", True),
                    "question_decomposition": item.get("question_decomposition") or [],
                }
            )
    nodes = _node_map(documents)
    edges = _build_entity_edges(nodes) + _build_keyword_edges(nodes)
    return _attach_records(name="musique", rows=rows, nodes=nodes, edges=edges, seed=seed, memory_fraction=memory_fraction)


def _load_iirc(seed: int, memory_fraction: float) -> DatasetBundle:
    path = RAW_ROOT / "iirc" / "dev.json"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents: dict[str, str] = {}
    for article in raw:
        title = str(article["title"])
        documents[title] = str(article.get("text", ""))
        for link in article.get("links", []) or []:
            target = str(link.get("target", ""))
            if target and target not in documents:
                documents[target] = ""
    rows: list[dict[str, object]] = []
    for article in raw:
        main_title = str(article["title"])
        for question in article.get("questions", []) or []:
            contexts = question.get("context") or []
            linked_titles = sorted(
                {
                    str(context.get("passage"))
                    for context in contexts
                    if str(context.get("passage", "")).lower() != "main"
                    and str(context.get("passage", ""))
                }
            )
            gold_ids = [main_title] + linked_titles
            answer = question.get("answer") or {}
            rows.append(
                {
                    "record_id": question.get("qid"),
                    "query": question.get("question", ""),
                    "gold_evidence_ids": gold_ids,
                    "task_type": "incomplete_information_qa",
                    "answer": answer,
                    "question_links": question.get("question_links") or [],
                    "has_external_link": bool(linked_titles),
                }
            )
    edges: list[ProtocolEdge] = []
    for article in raw:
        source = str(article["title"])
        for link in article.get("links", []) or []:
            target = str(link.get("target", ""))
            if not target or target not in documents or target == source:
                continue
            edges.append(
                ProtocolEdge(
                    source=source,
                    target=target,
                    relation="hyperlink_stub",
                    origin="dataset_metadata",
                    provenance_id=f"iirc-link:{source}:{target}",
                    confidence=1.0,
                    verified=True,
                )
            )
    nodes = _node_map(documents, node_kind="article_or_link_stub")
    edges.extend(_build_entity_edges(nodes))
    return _attach_records(name="iirc", rows=rows, nodes=nodes, edges=edges, seed=seed, memory_fraction=memory_fraction)


LOADERS = {
    "longmemeval": _load_longmemeval,
    "locomo": _load_locomo,
    "multihoprag": _load_multihoprag,
    "fever": _load_fever,
    "hotpotqa": _load_hotpot,
    "2wikimultihopqa": _load_2wiki,
    "musique": _load_musique,
    "iirc": _load_iirc,
    "multifc": _load_multifc,
}


def load_extension_bundle(name: str, *, seed: int = 13, memory_fraction: float = 0.65) -> DatasetBundle:
    key = str(name).lower()
    if key not in LOADERS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(LOADERS)}")
    return LOADERS[key](seed, memory_fraction)
