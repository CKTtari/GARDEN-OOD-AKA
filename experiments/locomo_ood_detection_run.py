import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import timedelta, datetime
from pathlib import Path

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

from longmemeval_ood_detection_run import (
    GRAPH_TEMP_FEATURE_INDICES,
    NEIGHBOR_FEATURE_INDICES,
    SEMANTIC_FEATURE_INDICES,
    STRUCTURE_FEATURE_INDICES,
    TEMPORAL_FEATURE_INDICES,
    TRACE_FEATURE_INDICES,
    TRACE_NO_STRUCTURE_INDICES,
    TRACE_NO_TEMPORAL_INDICES,
    TRACE_STRUCT_TEMP_ONLY_INDICES,
    add_keyword_bridge_edges,
    choose_weights,
    encode_texts,
    energy_score,
    fit_component_normalizer,
    fit_feature_normalizer,
    fit_lr_detector,
    gap_z,
    garden_components,
    gnn_msp_score,
    gnnsafe_energy_score,
    graph_neighbor_embeddings,
    lr_score,
    mahalanobis_fit,
    mahalanobis_score,
    mean_pool,
    multiplicative_trace_scores,
    normalize_components,
    normalize_text,
    retrieval_features,
    write_csv,
    write_text_replace,
)

import longmemeval_repair_cost_probe_run as repair_probe


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "locomo_hf"
PROCESSED_DIR = ROOT / "data" / "processed" / "locomo"
OUT_DIR = ROOT / "results"
TEX_DATA = ROOT / "results"

TURN_ID_RE = re.compile(r"^(scene_\d+)_session_(\d+)_turn_(\d+)$")
QUERY_ID_RE = re.compile(r"^(scene_\d+)_q_\d+$")
TITLE_RE = re.compile(r"Data time: (?P<clock>\d{2}:\d{2} [AP]M) on \w+ (?P<day>\d{2}) (?P<month>[A-Za-z]+), (?P<year>\d{4})")


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required LoCoMo file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def load_locomo_task(task):
    queries = read_json(RAW_DIR / f"{task}-queries_test.json")
    corpus = read_json(RAW_DIR / f"{task}-corpus_test.json")
    qrels = read_json(RAW_DIR / f"{task}-qrels_test.json")
    return queries, corpus, qrels


def parse_turn_id(turn_id):
    match = TURN_ID_RE.match(turn_id)
    if not match:
        raise ValueError(f"Unsupported LoCoMo corpus id: {turn_id}")
    return match.group(1), int(match.group(2)), int(match.group(3))


def parse_query_scene(query_id):
    match = QUERY_ID_RE.match(query_id)
    if not match:
        raise ValueError(f"Unsupported LoCoMo query id: {query_id}")
    return match.group(1)


def parse_locomo_title(title):
    match = TITLE_RE.search(title or "")
    if not match:
        raise ValueError(f"Unsupported LoCoMo title format: {title}")
    text = f"{match.group('clock')} {match.group('day')} {match.group('month')} {match.group('year')}"
    return datetime.strptime(text, "%I:%M %p %d %B %Y")


def add_node(nodes, scene_id, session_id, node_kind, timestamp, text, session_position, turn_position=None, corpus_id=None):
    node_idx = len(nodes)
    suffix = f"session_{session_position}" if turn_position is None else f"session_{session_position}::turn_{turn_position}"
    nodes.append(
        {
            "node_id": f"{scene_id}::{session_id}::{node_kind}_{suffix}",
            "corpus_id": corpus_id or "",
            "session_id": session_id,
            "node_kind": node_kind,
            "date": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": timestamp,
            "text": text,
            "position": node_idx,
            "session_position": session_position,
            "turn_position": -1 if turn_position is None else turn_position,
        }
    )
    return node_idx


def build_scene_records(corpus_rows, granularity, min_session=None, max_session=None):
    by_scene = defaultdict(list)
    for row in corpus_rows:
        scene_id, session_pos, turn_pos = parse_turn_id(row["id"])
        if min_session is not None and session_pos < min_session:
            continue
        if max_session is not None and session_pos > max_session:
            continue
        by_scene[scene_id].append(
            {
                "id": row["id"],
                "scene_id": scene_id,
                "session_position": session_pos,
                "turn_position": turn_pos,
                "timestamp": parse_locomo_title(row.get("title", "")),
                "text": normalize_text(row.get("text", "")),
            }
        )
    records = []
    corpus_to_node = {}
    for scene_id in sorted(by_scene):
        turns = sorted(by_scene[scene_id], key=lambda r: (r["session_position"], r["turn_position"]))
        if not turns:
            raise ValueError(f"Scene {scene_id} has no turns after min_session={min_session}, max_session={max_session}.")
        sessions = defaultdict(list)
        for turn in turns:
            sessions[turn["session_position"]].append(turn)
        nodes = []
        session_summary_indices = []
        session_turn_indices = []
        for session_pos in sorted(sessions):
            session_turns = sessions[session_pos]
            session_id = f"{scene_id}_session_{session_pos}"
            turn_indices = []
            if granularity in {"session", "hybrid"}:
                session_text = " ".join(t["text"] for t in session_turns if t["text"])
                if session_text:
                    summary_idx = add_node(
                        nodes,
                        scene_id,
                        session_id,
                        "session",
                        session_turns[0]["timestamp"],
                        session_text,
                        session_pos,
                    )
                    session_summary_indices.append(summary_idx)
                    if granularity == "session":
                        for turn in session_turns:
                            corpus_to_node[turn["id"]] = (len(records), summary_idx)
            if granularity in {"turn", "hybrid"}:
                for turn in session_turns:
                    if not turn["text"]:
                        continue
                    node_idx = add_node(
                        nodes,
                        scene_id,
                        session_id,
                        "turn",
                        turn["timestamp"],
                        turn["text"],
                        session_pos,
                        turn["turn_position"],
                        turn["id"],
                    )
                    corpus_to_node[turn["id"]] = (len(records), node_idx)
                    turn_indices.append(node_idx)
            session_turn_indices.append((session_pos, turn_indices))
        if len(nodes) < 2:
            raise ValueError(f"Scene {scene_id} has fewer than two non-empty nodes.")
        graph = nx.DiGraph()
        for idx, node in enumerate(nodes):
            graph.add_node(idx, **node)
        if granularity in {"session", "turn"}:
            for idx in range(len(nodes) - 1):
                graph.add_edge(idx, idx + 1, rel="temporal_next")
        if granularity == "hybrid":
            for idx in range(len(session_summary_indices) - 1):
                graph.add_edge(session_summary_indices[idx], session_summary_indices[idx + 1], rel="session_next")
            summary_by_session = {graph.nodes[idx]["session_position"]: idx for idx in session_summary_indices}
            for session_pos, turn_indices in session_turn_indices:
                for pos in range(len(turn_indices) - 1):
                    graph.add_edge(turn_indices[pos], turn_indices[pos + 1], rel="turn_next")
                summary_idx = summary_by_session.get(session_pos)
                if summary_idx is not None:
                    for turn_idx in turn_indices:
                        graph.add_edge(summary_idx, turn_idx, rel="contains")
                        graph.add_edge(turn_idx, summary_idx, rel="belongs_to")
        add_keyword_bridge_edges(graph, nodes)
        records.append(
            {
                "question_id": scene_id,
                "scene_id": scene_id,
                "question": "",
                "question_timestamp": max(t["timestamp"] for t in turns) + timedelta(days=1),
                "nodes": nodes,
                "graph": graph,
                "min_timestamp": min(t["timestamp"] for t in turns),
                "max_timestamp": max(t["timestamp"] for t in turns),
            }
        )
    scene_to_idx = {record["scene_id"]: idx for idx, record in enumerate(records)}
    fixed_corpus_to_node = {}
    for corpus_id, (_, node_idx) in corpus_to_node.items():
        scene_id, _, _ = parse_turn_id(corpus_id)
        fixed_corpus_to_node[corpus_id] = (scene_to_idx[scene_id], node_idx)
    return records, scene_to_idx, fixed_corpus_to_node


def qrel_map(qrels):
    out = defaultdict(list)
    for row in qrels:
        if int(row.get("score", 0)) <= 0:
            continue
        out[row["query-id"]].append(row["corpus-id"])
    return out


def build_queries(task_names, scene_records, scene_to_idx, corpus_to_node, limit_queries=None, prefix_session=None):
    all_queries = []
    seen_keys = set()
    qrel_audit = {
        "missing_corpus_ids": [],
        "wrong_scene_ids": [],
        "queries_with_invalid_qrels": 0,
        "invalid_qrel_count": 0,
    }
    for task in task_names:
        queries, _, qrels = load_locomo_task(task)
        rel = qrel_map(qrels)
        for row in queries:
            qid = row["id"]
            scene_id = parse_query_scene(qid)
            key = f"{task}::{qid}"
            if key in seen_keys:
                raise ValueError(f"Duplicate LoCoMo query key: {key}")
            seen_keys.add(key)
            if qid not in rel:
                raise ValueError(f"Query {qid} in {task} has no positive qrels.")
            graph_idx = scene_to_idx[scene_id]
            relevant_nodes = []
            evidence_sessions = []
            invalid_for_query = 0
            for corpus_id in rel[qid]:
                _, evidence_session, _ = parse_turn_id(corpus_id)
                evidence_sessions.append(evidence_session)
                if prefix_session is not None and evidence_session > prefix_session:
                    continue
                if corpus_id not in corpus_to_node:
                    qrel_audit["missing_corpus_ids"].append({"task": task, "query_id": qid, "corpus_id": corpus_id})
                    invalid_for_query += 1
                    continue
                corpus_graph_idx, node_idx = corpus_to_node[corpus_id]
                if corpus_graph_idx != graph_idx:
                    qrel_audit["wrong_scene_ids"].append({"task": task, "query_id": qid, "corpus_id": corpus_id})
                    invalid_for_query += 1
                    continue
                relevant_nodes.append(node_idx)
            if invalid_for_query:
                qrel_audit["queries_with_invalid_qrels"] += 1
                qrel_audit["invalid_qrel_count"] += invalid_for_query
            if prefix_session is None:
                if not relevant_nodes:
                    raise ValueError(f"Query {qid} in {task} has no valid qrel evidence node after corpus audit.")
                label_type = "id"
            else:
                max_evidence_session = max(evidence_sessions)
                label_type = "id" if max_evidence_session <= prefix_session else "temporal_ood"
                if label_type == "id" and not relevant_nodes:
                    raise ValueError(f"ID query {qid} in {task} has no valid evidence node inside prefix graph.")
            graph_record = scene_records[graph_idx]
            all_queries.append(
                {
                    "question_id": key,
                    "raw_query_id": qid,
                    "task": task,
                    "scene_id": scene_id,
                    "graph_index": graph_idx,
                    "question": normalize_text(row["text"]),
                    "question_timestamp": graph_record["question_timestamp"],
                    "relevant_node_indices": sorted(set(relevant_nodes)),
                    "evidence_sessions": sorted(evidence_sessions),
                    "max_evidence_session": max(evidence_sessions),
                    "label_type": label_type,
                }
            )
    all_queries.sort(key=lambda r: (r["task"], r["raw_query_id"]))
    if limit_queries is not None:
        all_queries = all_queries[:limit_queries]
    if not all_queries:
        raise ValueError("No LoCoMo queries loaded.")
    return all_queries, qrel_audit


def query_graph_semantic_support(query_embs, node_embs, top_k):
    out = np.zeros((len(query_embs), len(node_embs)), dtype=np.float32)
    for qi, qe in enumerate(query_embs):
        for gi, nodes in enumerate(node_embs):
            sims = nodes @ qe
            k = min(top_k, len(sims))
            out[qi, gi] = float(np.mean(np.sort(sims)[-k:]))
    return out


def make_pairs(query_records, graph_records, graph_embs, query_embs, node_embs, seed, pairs_per_query, close_threshold, far_threshold, hard_top_k):
    rng = random.Random(seed)
    graph_matrix = np.vstack(graph_embs)
    graph_sim = graph_matrix @ graph_matrix.T
    support = query_graph_semantic_support(query_embs, node_embs, hard_top_k)
    pairs = []
    for qi, query in enumerate(query_records):
        own = query["graph_index"]
        pairs.append((qi, own, "id"))
        others = [gi for gi in range(len(graph_records)) if gi != own]
        close = [gi for gi in others if support[qi, gi] >= close_threshold]
        far = [gi for gi in others if graph_sim[own, gi] <= far_threshold]
        if len(close) < pairs_per_query:
            close = sorted(others, key=lambda gi: support[qi, gi], reverse=True)
        if len(far) < pairs_per_query:
            far = sorted(others, key=lambda gi: graph_sim[own, gi])
        for gi in rng.sample(close, min(pairs_per_query, len(close))):
            pairs.append((qi, gi, "joint_ood"))
        for gi in rng.sample(far, min(pairs_per_query, len(far))):
            pairs.append((qi, gi, "semantic_ood"))
    return pairs


def make_prefix_pairs(
    query_records,
    graph_records,
    graph_embs,
    query_embs,
    node_embs,
    seed,
    pairs_per_query,
    close_threshold,
    far_threshold,
    hard_top_k,
    include_cross_scene,
):
    rng = random.Random(seed)
    graph_matrix = np.vstack(graph_embs)
    graph_sim = graph_matrix @ graph_matrix.T
    support = query_graph_semantic_support(query_embs, node_embs, hard_top_k)
    pairs = []
    for qi, query in enumerate(query_records):
        own = query["graph_index"]
        label_type = query.get("label_type")
        if label_type == "id":
            pairs.append((qi, own, "id"))
        elif label_type == "temporal_ood":
            pairs.append((qi, own, "temporal_ood"))
        else:
            raise ValueError(f"Unexpected prefix label type for {query['question_id']}: {label_type}")
        if label_type != "id" or not include_cross_scene:
            continue
        others = [gi for gi in range(len(graph_records)) if gi != own]
        close = [gi for gi in others if support[qi, gi] >= close_threshold]
        far = [gi for gi in others if graph_sim[own, gi] <= far_threshold]
        if len(close) < pairs_per_query:
            close = sorted(others, key=lambda gi: support[qi, gi], reverse=True)
        if len(far) < pairs_per_query:
            far = sorted(others, key=lambda gi: graph_sim[own, gi])
        for gi in rng.sample(close, min(pairs_per_query, len(close))):
            pairs.append((qi, gi, "joint_ood"))
        for gi in rng.sample(far, min(pairs_per_query, len(far))):
            pairs.append((qi, gi, "semantic_ood"))
    return pairs


def evaluate_by_types(labels, types, method_scores):
    rows = []
    labels_arr = np.asarray(labels)
    ood_types = sorted({typ for typ in types if typ != "id"})
    for method, scores in method_scores.items():
        scores_arr = np.asarray(scores)
        row = {
            "method": method,
            "overall_auroc": roc_auc(labels_arr, scores_arr),
            "overall_fpr95": fpr95(labels_arr, scores_arr),
        }
        for typ in ood_types:
            mask = np.asarray([(t == "id" or t == typ) for t in types])
            row[f"{typ}_auroc"] = roc_auc(labels_arr[mask], scores_arr[mask])
            row[f"{typ}_fpr95"] = fpr95(labels_arr[mask], scores_arr[mask])
        rows.append(row)
    return rows


def roc_auc(labels, scores):
    from sklearn.metrics import roc_auc_score

    if len(set(labels.tolist())) != 2:
        raise ValueError("AUROC requires both ID and OOD labels in the evaluated split.")
    return roc_auc_score(labels, scores)


def fpr95(labels, scores):
    from longmemeval_ood_detection_run import fpr_at_95_tpr

    return fpr_at_95_tpr(labels, scores)


def split_pairs(query_records, pairs, seed, val_ratio, split_mode):
    rng = random.Random(seed)
    if split_mode == "scene":
        units = sorted({q["scene_id"] for q in query_records})
        rng.shuffle(units)
        split = max(1, min(len(units) - 1, int(val_ratio * len(units))))
        val_units = set(units[:split])
        is_val = lambda qi: query_records[qi]["scene_id"] in val_units
    elif split_mode == "query":
        units = list(range(len(query_records)))
        rng.shuffle(units)
        split = max(1, min(len(units) - 1, int(val_ratio * len(units))))
        val_units = set(units[:split])
        is_val = lambda qi: qi in val_units
    else:
        raise ValueError(f"Unknown split mode: {split_mode}")
    val_pairs = [p for p in pairs if is_val(p[0])]
    test_pairs = [p for p in pairs if not is_val(p[0])]
    if not val_pairs or not test_pairs:
        raise ValueError("LoCoMo split produced empty validation or test pairs.")
    return val_pairs, test_pairs


def selected_tasks(task):
    if task == "both":
        return ["single_hop", "multi_hop"]
    if task in {"single_hop", "multi_hop"}:
        return [task]
    raise ValueError(f"Unknown LoCoMo task: {task}")


REPAIR_FEATURE_INDICES = [14, 15, 16, 17, 18]


def feature_names():
    return [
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
        "repair_cost",
        "repair_nodes",
        "repair_residual_uncovered",
        "repair_components_remaining",
        "repair_initial_weighted_token_coverage",
    ]


def acquisition_feature_names():
    return [
        "memory_energy",
        "memory_neighbor_energy",
        "memory_gnn_msp",
        "memory_structure_score",
        "memory_max_sim",
        "memory_topk_sim_mean",
        "memory_topk_sim_std",
        "memory_max_neighbor_sim",
        "memory_max_token_coverage",
        "memory_topk_token_coverage",
        "memory_min_date_gap_log1p",
        "memory_mean_date_gap_log1p",
        "memory_top_edge_density",
        "memory_top_sim01_mean",
        "external_energy",
        "external_neighbor_energy",
        "external_gnn_msp",
        "external_structure_score",
        "external_max_sim",
        "external_topk_sim_mean",
        "external_topk_sim_std",
        "external_max_neighbor_sim",
        "external_max_token_coverage",
        "external_topk_token_coverage",
        "external_min_date_gap_log1p",
        "external_mean_date_gap_log1p",
        "external_top_edge_density",
        "external_top_sim01_mean",
        "acquisition_energy_gain",
        "acquisition_max_sim_gain",
        "acquisition_topk_gain",
        "acquisition_token_gain",
        "acquisition_temporal_tension",
        "acquisition_external_coherence",
        "acquisition_structural_gain",
    ]


ACQ_MEMORY_INDICES = list(range(14))
ACQ_EXTERNAL_INDICES = list(range(14, 28))
ACQ_GAIN_INDICES = list(range(28, 35))
ACQ_SEMANTIC_INDICES = [0, 4, 5, 6, 8, 9, 13]
ACQ_EXTERNAL_SEMANTIC_INDICES = [14, 18, 19, 20, 22, 23, 27]
ACQ_AKA_INDICES = ACQ_SEMANTIC_INDICES + [29, 30, 31, 33]
ACQ_AKA_NO_EXTERNAL_INDICES = ACQ_SEMANTIC_INDICES
ACQ_AKA_NO_TEMPORAL_INDICES = ACQ_AKA_INDICES
ACQ_AKA_NO_STRUCTURE_INDICES = ACQ_SEMANTIC_INDICES + [29, 30, 31]
ACQ_AKA_EXTERNAL_ONLY_INDICES = [29, 30, 31, 33]


def external_candidates_single(query_tokens, token_weights, query_emb, external_emb, external_cache, args):
    semantic = repair_probe.node_semantic_support(query_emb, external_emb)
    total_weight = sum(token_weights.values()) if token_weights else 1.0
    order = np.argsort(-semantic)[: min(args.candidate_per_graph, len(semantic))].tolist()
    candidates = []
    for node_idx in order:
        toks = external_cache["token_sets"][node_idx]
        lexical_gain = sum(token_weights[tok] for tok in set(query_tokens) & toks) / float(max(total_weight, 1e-8))
        candidates.append(
            {
                "graph_index": 1,
                "node_index": node_idx,
                "semantic": float(semantic[node_idx]),
                "token_set": toks,
                "lexical_gain": lexical_gain,
            }
        )
    return candidates


def compute_locomo_repair_features(query_records, q_emb, scene_records, external_records, node_embs, external_node_embs, args):
    token_idf = repair_probe.build_token_idf(scene_records + external_records)
    default_idf = float(np.mean(list(token_idf.values()))) if token_idf else 1.0
    caches = [repair_probe.build_graph_cache(scene_records[gi], node_embs[gi], args.bridge_hops) for gi in range(len(scene_records))]
    external_caches = [repair_probe.build_graph_cache(external_records[gi], external_node_embs[gi], args.bridge_hops) for gi in range(len(external_records))]
    repair_features = []
    for idx, query in enumerate(query_records, 1):
        gi = query["graph_index"]
        repair_probe.node_embs_global = [node_embs[gi], external_node_embs[gi]]
        query_tokens = repair_probe.tokenize_query(query)
        token_weights = repair_probe.weighted_token_mass(query_tokens, token_idf, default_idf)
        selected, covered_tokens, _ = repair_probe.greedy_support_frontier(
            query_tokens, token_weights, q_emb[idx - 1], caches[gi], args.frontier_k, args.novelty_floor
        )
        components, component_map = repair_probe.support_components(selected, caches[gi], args.bridge_hops)
        candidates = external_candidates_single(query_tokens, token_weights, q_emb[idx - 1], external_node_embs[gi], external_caches[gi], args)
        repair = repair_probe.greedy_repair_cost(
            query_tokens,
            token_weights,
            selected,
            covered_tokens,
            component_map,
            components,
            caches[gi],
            candidates,
            args,
        )
        repair_features.append(
            np.asarray(
                [
                    float(repair["repair_cost"]),
                    float(repair["repair_nodes"]),
                    float(repair["residual_uncovered"]),
                    float(repair["components_remaining"]),
                    float(sum(token_weights[tok] for tok in covered_tokens) / float(max(sum(token_weights.values()), 1e-8))),
                ],
                dtype=np.float32,
            )
        )
        if idx % 500 == 0:
            print(f"  repair featurized {idx}/{len(query_records)}", flush=True)
    return np.vstack(repair_features)


def multiplicative_locomo_aka_scores(acq_features, normalizer):
    acq_features = np.asarray(acq_features, dtype=np.float32)
    external_support = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                np.mean(
                    np.vstack(
                        [
                            gap_z(acq_features[:, 14], normalizer, 14, False),
                            gap_z(acq_features[:, 18], normalizer, 18, True),
                            gap_z(acq_features[:, 19], normalizer, 19, True),
                            gap_z(acq_features[:, 23], normalizer, 23, True),
                            gap_z(acq_features[:, 27], normalizer, 27, True),
                        ]
                    ),
                    axis=0,
                ),
                -30.0,
                30.0,
            )
        )
    )
    acquisition_gain = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                np.mean(
                    np.vstack(
                        [
                            gap_z(acq_features[:, 29], normalizer, 29, True),
                            gap_z(acq_features[:, 30], normalizer, 30, True),
                            gap_z(acq_features[:, 31], normalizer, 31, True),
                        ]
                    ),
                    axis=0,
                ),
                -30.0,
                30.0,
            )
        )
    )
    bridge_gap = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                np.mean(
                    np.vstack(
                        [
                            gap_z(acq_features[:, 3], normalizer, 3, True),
                            gap_z(acq_features[:, 11], normalizer, 11, True),
                            gap_z(acq_features[:, 32], normalizer, 32, True),
                            gap_z(acq_features[:, 33], normalizer, 33, True),
                            gap_z(acq_features[:, 34], normalizer, 34, True),
                        ]
                    ),
                    axis=0,
                ),
                -30.0,
                30.0,
            )
        )
    )
    return external_support * acquisition_gain * bridge_gap


def acquisition_features(query_record, memory_feats, external_feats):
    memory_feats = np.asarray(memory_feats, dtype=np.float32)
    external_feats = np.asarray(external_feats, dtype=np.float32)
    energy_gain = float(memory_feats[0] - external_feats[0])
    max_sim_gain = float(external_feats[4] - memory_feats[4])
    topk_gain = float(external_feats[5] - memory_feats[5])
    token_gain = float(external_feats[9] - memory_feats[9])
    temporal_tension = float(external_feats[11] - memory_feats[11])
    external_coherence = float(external_feats[12] * external_feats[13])
    structural_gain = float(external_feats[12] - memory_feats[12])
    return np.concatenate(
        [
            memory_feats,
            external_feats,
            np.asarray(
                [
                    energy_gain,
                    max_sim_gain,
                    topk_gain,
                    token_gain,
                    temporal_tension,
                    external_coherence,
                    structural_gain,
                ],
                dtype=np.float32,
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["single_hop", "multi_hop", "both"], default="both")
    parser.add_argument("--protocol", choices=["prefix_evidence", "prefix_acquisition", "cross_scene"], default="prefix_evidence")
    parser.add_argument("--prefix-session", type=int, default=15)
    parser.add_argument("--include-cross-scene", action="store_true")
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--granularity", choices=["turn", "session", "hybrid"], default="hybrid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pairs-per-query", type=int, default=1)
    parser.add_argument("--close-threshold", type=float, default=0.55)
    parser.add_argument("--far-threshold", type=float, default=0.25)
    parser.add_argument("--anchor-k", type=int, default=5)
    parser.add_argument("--hard-top-k", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument(
        "--structure-score", choices=["local_absence", "local_gap", "dispersion", "hybrid"], default="local_absence"
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--val-ratio", type=float, default=0.7)
    parser.add_argument("--split-mode", choices=["scene", "query"], default="scene")
    parser.add_argument("--write-pair-scores", action="store_true")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--frontier-k", type=int, default=5)
    parser.add_argument("--novelty-floor", type=float, default=0.15)
    parser.add_argument("--bridge-hops", type=int, default=3)
    parser.add_argument("--candidate-per-graph", type=int, default=10)
    parser.add_argument("--bridge-sim", type=float, default=0.75)
    parser.add_argument("--max-repair-nodes", type=int, default=4)
    parser.add_argument("--max-uncovered-tokens", type=int, default=0)
    parser.add_argument("--component-penalty", type=float, default=0.75)
    parser.add_argument("--knn-k", type=int, default=10)
    args = parser.parse_args()

    if args.promote and args.limit_queries is not None:
        raise ValueError("--promote is only allowed for full LoCoMo runs without --limit-queries.")

    start = time.time()
    print("[1/8] Loading LoCoMo raw JSON", flush=True)
    tasks = selected_tasks(args.task)
    corpus = load_locomo_task(tasks[0])[1]
    prefix_session = args.prefix_session if args.protocol in {"prefix_evidence", "prefix_acquisition"} else None
    scene_records, scene_to_idx, corpus_to_node = build_scene_records(corpus, args.granularity, max_session=prefix_session)
    external_records = None
    external_corpus_to_node = None
    if args.protocol in {"prefix_evidence", "prefix_acquisition"}:
        external_records, external_scene_to_idx, external_corpus_to_node = build_scene_records(
            corpus, args.granularity, min_session=prefix_session + 1
        )
        if sorted(external_scene_to_idx) != sorted(scene_to_idx):
            raise ValueError("Prefix memory scenes and external acquisition scenes do not match.")
    query_records, qrel_audit = build_queries(
        tasks,
        scene_records,
        scene_to_idx,
        corpus_to_node,
        args.limit_queries,
        prefix_session=prefix_session,
    )
    label_counts = Counter(q.get("label_type", "id") for q in query_records)
    print(
        f"Loaded scenes={len(scene_records)} queries={len(query_records)} tasks={tasks} label_counts={dict(label_counts)} nodes={sum(len(r['nodes']) for r in scene_records)}",
        flush=True,
    )
    if external_records is not None:
        print(f"Loaded external acquisition nodes={sum(len(r['nodes']) for r in external_records)}", flush=True)
    if qrel_audit["invalid_qrel_count"]:
        print(f"LoCoMo qrel audit: {qrel_audit}", flush=True)

    print("[2/8] Loading sentence encoder", flush=True)
    model = SentenceTransformer(args.model, local_files_only=True)

    print("[3/8] Encoding queries and memory nodes", flush=True)
    q_emb = encode_texts(model, [r["question"] for r in query_records], args.batch_size)
    all_node_texts = []
    spans = []
    offset = 0
    for record in scene_records:
        texts = [n["text"] for n in record["nodes"]]
        all_node_texts.extend(texts)
        spans.append((offset, offset + len(texts)))
        offset += len(texts)
    node_all = encode_texts(model, all_node_texts, args.batch_size)
    node_embs = [node_all[s:e] for s, e in spans]
    nbr_embs = [graph_neighbor_embeddings(r, e) for r, e in zip(scene_records, node_embs)]
    graph_embs = [mean_pool(e) for e in node_embs]
    external_node_embs = None
    external_nbr_embs = None
    external_graph_embs = None
    if external_records is not None:
        external_node_texts = []
        external_spans = []
        offset = 0
        for record in external_records:
            texts = [n["text"] for n in record["nodes"]]
            external_node_texts.extend(texts)
            external_spans.append((offset, offset + len(texts)))
            offset += len(texts)
        external_node_all = encode_texts(model, external_node_texts, args.batch_size)
        external_node_embs = [external_node_all[s:e] for s, e in external_spans]
        external_nbr_embs = [graph_neighbor_embeddings(r, e) for r, e in zip(external_records, external_node_embs)]
        external_graph_embs = [mean_pool(e) for e in external_node_embs]

    print("[4/8] Writing processed metadata", flush=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(RAW_DIR.relative_to(ROOT)),
        "tasks": tasks,
        "scenes": len(scene_records),
        "queries": len(query_records),
        "nodes": int(sum(len(r["nodes"]) for r in scene_records)),
        "external_nodes": int(sum(len(r["nodes"]) for r in external_records)) if external_records is not None else 0,
        "model": args.model,
        "granularity": args.granularity,
        "protocol": args.protocol,
        "prefix_session": prefix_session,
        "query_label_counts": dict(label_counts),
        "structure_score": args.structure_score,
        "split_mode": args.split_mode,
        "qrel_audit": qrel_audit,
        "seed": args.seed,
        "note": "Real LoCoMo query/corpus/qrels rows from mteb/LoCoMo. Qrels validate ID evidence but are not used as detector features.",
    }
    write_text_replace(PROCESSED_DIR / "metadata.json", json.dumps(meta, indent=2))

    print("[5/8] Constructing LoCoMo query-graph ID/OOD pairs", flush=True)
    if args.protocol in {"prefix_evidence", "prefix_acquisition"}:
        pairs = make_prefix_pairs(
            query_records,
            scene_records,
            graph_embs,
            q_emb,
            node_embs,
            args.seed,
            args.pairs_per_query,
            args.close_threshold,
            args.far_threshold,
            args.hard_top_k,
            args.include_cross_scene and args.protocol == "prefix_evidence",
        )
    else:
        pairs = make_pairs(
            query_records,
            scene_records,
            graph_embs,
            q_emb,
            node_embs,
            args.seed,
            args.pairs_per_query,
            args.close_threshold,
            args.far_threshold,
            args.hard_top_k,
        )
    val_pairs, test_pairs = split_pairs(query_records, pairs, args.seed, args.val_ratio, args.split_mode)
    print(f"pairs={len(pairs)} val={len(val_pairs)} test={len(test_pairs)} types={Counter(t for _, _, t in pairs)}", flush=True)

    query_repair_features = None
    if args.protocol == "prefix_evidence" and external_records is not None and external_node_embs is not None:
        print("[5.5/8] Computing repair-cost features", flush=True)
        query_repair_features = compute_locomo_repair_features(
            query_records, q_emb, scene_records, external_records, node_embs, external_node_embs, args
        )

    val_id_qindices = sorted({p[0] for p in val_pairs if p[2] == "id"})
    if len(val_id_qindices) >= 2:
        knn_id_model = NearestNeighbors(n_neighbors=max(1, min(args.knn_k, len(val_id_qindices))), metric="cosine")
        knn_id_model.fit(q_emb[val_id_qindices])
    else:
        raise ValueError("KNN-IDQuery baseline requires at least two validation ID queries.")

    print("[6/8] Fitting Mahalanobis baseline and calibrating detectors", flush=True)
    graph_matrix = np.vstack(graph_embs)
    mean, precision = mahalanobis_fit(graph_matrix)

    def pair_components(pair):
        qi, gi, _ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        sims = nodes @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        return garden_components(
            qe, nodes, nbr, scene_records[gi], anchors, args.cutoff, args.anchor_k, args.temperature, args.structure_score
        )

    val_components = np.vstack([pair_components(p) for p in val_pairs])
    val_labels = np.asarray([0 if p[2] == "id" else 1 for p in val_pairs])
    normalizer = fit_component_normalizer(val_components)
    val_components_norm = normalize_components(val_components, normalizer)
    weights = choose_weights(val_labels, val_components_norm)
    weights_no_struct = choose_weights(val_labels, val_components_norm, fixed_zero={1})
    weights_no_nbr = choose_weights(val_labels, val_components_norm, fixed_zero={2})
    print(f"selected_weights alpha,beta,gamma={weights}", flush=True)
    print(f"ablation_weights no_struct={weights_no_struct} no_nbr={weights_no_nbr}", flush=True)

    def pair_features(pair):
        qi, gi, _ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        sims = nodes @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        feats = retrieval_features(
            query_records[qi],
            scene_records[gi],
            qe,
            nodes,
            nbr,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        if query_repair_features is not None:
            feats = np.hstack([feats, query_repair_features[qi]])
        return feats

    val_features = np.vstack([pair_features(p) for p in val_pairs])
    feature_normalizer = fit_feature_normalizer(val_features)
    acq_feature_normalizer = None
    if args.protocol == "prefix_acquisition":
        if external_records is None or external_node_embs is None or external_nbr_embs is None:
            raise ValueError("prefix_acquisition requires external records and embeddings.")

        def pair_acquisition_features(pair):
            qi, gi, _ = pair
            qe = q_emb[qi]
            nodes = node_embs[gi]
            nbr = nbr_embs[gi]
            sims = nodes @ qe
            anchors = np.argsort(-sims)[: args.anchor_k].tolist()
            memory_feats = retrieval_features(
                query_records[qi],
                scene_records[gi],
                qe,
                nodes,
                nbr,
                anchors,
                args.temperature,
                args.structure_score,
                args.cutoff,
                args.anchor_k,
            )
            external_nodes = external_node_embs[gi]
            external_nbr = external_nbr_embs[gi]
            external_sims = external_nodes @ qe
            external_anchors = np.argsort(-external_sims)[: args.anchor_k].tolist()
            external_feats = retrieval_features(
                query_records[qi],
                external_records[gi],
                qe,
                external_nodes,
                external_nbr,
                external_anchors,
                args.temperature,
                args.structure_score,
                args.cutoff,
                args.anchor_k,
            )
            return acquisition_features(query_records[qi], memory_feats, external_feats)

        val_acq_features = np.vstack([pair_acquisition_features(p) for p in val_pairs])
        acq_feature_normalizer = fit_feature_normalizer(val_acq_features)
        lr_trace = fit_lr_detector(val_acq_features, val_labels, ACQ_AKA_INDICES)
        lr_semantic = fit_lr_detector(val_acq_features, val_labels, ACQ_SEMANTIC_INDICES)
        lr_external_semantic = fit_lr_detector(val_acq_features, val_labels, ACQ_EXTERNAL_SEMANTIC_INDICES)
        lr_trace_no_structure = fit_lr_detector(val_acq_features, val_labels, ACQ_AKA_NO_STRUCTURE_INDICES)
        lr_trace_no_temporal = fit_lr_detector(val_acq_features, val_labels, ACQ_AKA_NO_TEMPORAL_INDICES)
        lr_trace_struct_temp_only = fit_lr_detector(val_acq_features, val_labels, ACQ_AKA_EXTERNAL_ONLY_INDICES)
        lr_graph_full = fit_lr_detector(val_acq_features, val_labels)
    else:
        lr_trace = fit_lr_detector(val_features, val_labels, TRACE_FEATURE_INDICES)
        lr_semantic = fit_lr_detector(val_features, val_labels, SEMANTIC_FEATURE_INDICES)
        lr_external_semantic = None
        lr_trace_no_structure = fit_lr_detector(val_features, val_labels, TRACE_NO_STRUCTURE_INDICES)
        lr_trace_no_temporal = fit_lr_detector(val_features, val_labels, TRACE_NO_TEMPORAL_INDICES)
        lr_trace_struct_temp_only = fit_lr_detector(val_features, val_labels, TRACE_STRUCT_TEMP_ONLY_INDICES)
        lr_graph_full = fit_lr_detector(val_features, val_labels)

    print("[6.5/8] Adaptive Component Activation (ACA)", flush=True)
    from garden_adaptive_core import (
        adaptive_component_selection_exhaustive,
        fit_mc_dropout,
        mc_dropout_scores,
        incremental_ood_simulation,
        select_garden_detector_family,
    )

    if args.protocol == "prefix_acquisition":
        aca_features = val_acq_features
        aca_components = {
            "semantic": SEMANTIC_FEATURE_INDICES,
            "neighbor": NEIGHBOR_FEATURE_INDICES,
            "structure": STRUCTURE_FEATURE_INDICES,
            "temporal": TEMPORAL_FEATURE_INDICES,
            "ag": ACQ_GAIN_INDICES,
            "external_semantic": ACQ_EXTERNAL_SEMANTIC_INDICES,
        }
        evidence_union_heads = {
            "semantic": ACQ_SEMANTIC_INDICES,
            "boundary": sorted(
                set(NEIGHBOR_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES)
            ),
            "external": sorted(
                set(ACQ_EXTERNAL_SEMANTIC_INDICES + [28, 29, 30, 31, 32, 33, 34])
            ),
        }
        evidence_margin_specs = {
            "semantic": [(0, 1), (4, -1), (5, -1), (8, -1), (9, -1), (13, -1)],
            "boundary": [(1, 1), (2, 1), (3, 1), (7, -1), (10, 1), (11, 1), (12, -1)],
            "external": (
                [(14, -1), (18, 1), (19, 1), (23, 1), (27, 1)]
                + [(28, 1), (29, 1), (30, 1), (31, 1), (32, -1), (33, 1), (34, 1)]
            ),
        }
    else:
        aca_features = val_features
        aca_components = {
            "semantic": SEMANTIC_FEATURE_INDICES,
            "neighbor": NEIGHBOR_FEATURE_INDICES,
            "structure": STRUCTURE_FEATURE_INDICES,
            "temporal": TEMPORAL_FEATURE_INDICES,
        }
        if query_repair_features is not None:
            aca_components["repair"] = REPAIR_FEATURE_INDICES
        boundary_head = sorted(set(NEIGHBOR_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES))
        if query_repair_features is not None:
            boundary_head = sorted(set(boundary_head + REPAIR_FEATURE_INDICES))
        evidence_union_heads = {
            "semantic": SEMANTIC_FEATURE_INDICES,
            "boundary": boundary_head,
        }
        evidence_margin_specs = {
            "semantic": [(0, 1), (4, -1), (5, -1), (8, -1), (9, -1), (13, -1)],
            "boundary": [(1, 1), (2, 1), (3, 1), (7, -1), (10, 1), (11, 1), (12, -1)]
            + ([(14, -1), (15, -1), (16, -1), (17, -1), (18, 1)] if query_repair_features is not None else []),
        }
    val_types = [p[2] for p in val_pairs]
    aca_names, aca_indices, aca_score, aca_history = adaptive_component_selection_exhaustive(
        aca_features, val_labels, val_types, aca_components, base="auto", criterion="joint_weighted"
    )
    print(f"ACA selected components: {aca_names} (val_score={aca_score:.4f})", flush=True)
    for step_name, step_score in aca_history:
        print(f"  ACA step: +{step_name} -> score={step_score:.4f}", flush=True)
    selection_margin = 0.01
    garden_score_fn, garden_selection, garden_candidate_metrics = select_garden_detector_family(
        aca_features,
        val_labels,
        val_types,
        aca_components,
        aca_names,
        aca_indices,
        criterion="joint_weighted",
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
    print("[6.6/8] Training GARDEN-UQ uncertainty estimator", flush=True)
    mc_dropout_model = fit_mc_dropout(
        aca_features,
        val_labels,
        list(range(len(val_labels))),
        garden_selection["feature_indices"],
        seed=args.seed,
        hidden_dim=32,
        dropout_p=0.2,
        epochs=120,
        lr=0.003,
    )

    print("[7/8] Scoring test pairs", flush=True)
    scoring_start = time.time()
    labels = []
    types = []
    method_scores = {
        "Energy": [],
        "Mahalanobis": [],
        "GNN-MSP": [],
        "GNNSafe-Energy": [],
        "GARDEN": [],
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
        "KNN-IDQuery": [],
    }
    if args.protocol == "prefix_acquisition":
        method_scores["External-Energy"] = []
        method_scores["External-MaxSim"] = []
        method_scores["External-TopKMean"] = []
        method_scores["External-TokenCoverage"] = []
        method_scores["External-semantic-LR"] = []
        method_scores["Acquisition-Gain"] = []
    pair_score_rows = []
    test_feature_rows = []
    test_acq_feature_rows = []
    for idx, pair in enumerate(test_pairs, 1):
        qi, gi, typ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        sims = nodes @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        labels.append(0 if typ == "id" else 1)
        types.append(typ)
        energy = energy_score(qe, nodes, args.temperature)
        maha = mahalanobis_score(qe, mean, precision)
        msp = gnn_msp_score(qe, nbr)
        gnnsafe = gnnsafe_energy_score(qe, nodes, scene_records[gi], args.temperature)
        components_raw = garden_components(
            qe, nodes, nbr, scene_records[gi], anchors, args.cutoff, args.anchor_k, args.temperature, args.structure_score
        )
        components_norm = normalize_components(components_raw, normalizer)
        garden = float(components_norm @ np.asarray(weights, dtype=np.float32))
        garden_no_struct = float(components_norm @ np.asarray(weights_no_struct, dtype=np.float32))
        garden_no_nbr = float(components_norm @ np.asarray(weights_no_nbr, dtype=np.float32))
        feats = retrieval_features(
            query_records[qi],
            scene_records[gi],
            qe,
            nodes,
            nbr,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        if query_repair_features is not None:
            feats = np.hstack([feats, query_repair_features[qi]])
        test_feature_rows.append(feats)
        method_scores["Energy"].append(energy)
        method_scores["Mahalanobis"].append(maha)
        method_scores["GNN-MSP"].append(msp)
        method_scores["GNNSafe-Energy"].append(gnnsafe)
        method_scores["GARDEN"].append(garden)
        method_scores["GARDEN-no-struct"].append(garden_no_struct)
        method_scores["GARDEN-no-nbr"].append(garden_no_nbr)
        method_scores["MaxSim"].append(-float(feats[4]))
        method_scores["TopKMean"].append(-float(feats[5]))
        method_scores["Neighbor-Energy"].append(float(feats[1]))
        knn_dist = float(knn_id_model.kneighbors(qe.reshape(1, -1))[0].mean())
        method_scores["KNN-IDQuery"].append(knn_dist)
        acq_feats = None
        external_feats = None
        if args.protocol == "prefix_acquisition":
            external_nodes = external_node_embs[gi]
            external_nbr = external_nbr_embs[gi]
            external_sims = external_nodes @ qe
            external_anchors = np.argsort(-external_sims)[: args.anchor_k].tolist()
            external_feats = retrieval_features(
                query_records[qi],
                external_records[gi],
                qe,
                external_nodes,
                external_nbr,
                external_anchors,
                args.temperature,
                args.structure_score,
                args.cutoff,
                args.anchor_k,
            )
            acq_feats = acquisition_features(query_records[qi], feats, external_feats)
            test_acq_feature_rows.append(acq_feats)
            method_scores["External-Energy"].append(float(external_feats[0]))
            method_scores["External-MaxSim"].append(float(external_feats[4]))
            method_scores["External-TopKMean"].append(float(external_feats[5]))
            method_scores["External-TokenCoverage"].append(float(external_feats[9]))
            method_scores["Acquisition-Gain"].append(float(acq_feats[30]))
        if args.write_pair_scores:
            pair_row = {
                    "pair_index": idx,
                    "query_record": query_records[qi]["question_id"],
                    "query_scene": query_records[qi]["scene_id"],
                    "graph_record": scene_records[gi]["scene_id"],
                    "type": typ,
                    "label": 0 if typ == "id" else 1,
                    "energy": energy,
                    "mahalanobis": maha,
                    "gnn_msp": msp,
                    "gnnsafe_energy": gnnsafe,
                    "garden": garden,
                    "garden_no_struct": garden_no_struct,
                    "garden_no_nbr": garden_no_nbr,
                    "max_sim": float(feats[4]),
                    "topk_sim_mean": float(feats[5]),
                    "max_token_coverage": float(feats[8]),
                    "topk_token_coverage": float(feats[9]),
                    "min_date_gap_log1p": float(feats[10]),
                    "mean_date_gap_log1p": float(feats[11]),
                    "top_edge_density": float(feats[12]),
                    "top_sim01_mean": float(feats[13]),
                }
            if acq_feats is not None and external_feats is not None:
                pair_row.update(
                    {
                        "external_energy": float(external_feats[0]),
                        "external_max_sim": float(external_feats[4]),
                        "external_topk_sim_mean": float(external_feats[5]),
                        "external_topk_token_coverage": float(external_feats[9]),
                        "external_mean_date_gap_log1p": float(external_feats[11]),
                        "external_top_edge_density": float(external_feats[12]),
                        "acquisition_energy_gain": float(acq_feats[28]),
                        "acquisition_max_sim_gain": float(acq_feats[29]),
                        "acquisition_topk_gain": float(acq_feats[30]),
                        "acquisition_token_gain": float(acq_feats[31]),
                        "acquisition_temporal_tension": float(acq_feats[32]),
                        "acquisition_external_coherence": float(acq_feats[33]),
                        "acquisition_structural_gain": float(acq_feats[34]),
                    }
                )
            if query_repair_features is not None:
                pair_row.update(
                    {
                        "repair_cost": float(feats[14]),
                        "repair_nodes": float(feats[15]),
                        "repair_residual_uncovered": float(feats[16]),
                        "repair_components_remaining": float(feats[17]),
                        "repair_initial_weighted_token_coverage": float(feats[18]),
                    }
                )
            pair_score_rows.append(pair_row)
        if idx % 200 == 0:
            print(f"  scored {idx}/{len(test_pairs)}", flush=True)

    test_features = np.vstack(test_feature_rows)
    score_features = np.vstack(test_acq_feature_rows) if args.protocol == "prefix_acquisition" else test_features
    test_mc_mean, test_mc_var, test_mc_entropy = mc_dropout_scores(mc_dropout_model, score_features, samples=30)
    semantic_lr_scores = lr_score(lr_semantic, score_features)
    trace_scores = lr_score(lr_trace, score_features)
    garden_aca_scores = garden_score_fn(score_features)
    trace_no_structure_scores = lr_score(lr_trace_no_structure, score_features)
    trace_no_temporal_scores = lr_score(lr_trace_no_temporal, score_features)
    trace_struct_temp_only_scores = lr_score(lr_trace_struct_temp_only, score_features)
    graph_full_scores = lr_score(lr_graph_full, score_features)
    external_semantic_scores = lr_score(lr_external_semantic, score_features) if lr_external_semantic is not None else None
    method_scores["TRACE-semantic"] = semantic_lr_scores.tolist()
    method_scores["TRACE"] = trace_scores.tolist()
    method_scores["GARDEN"] = garden_aca_scores.tolist()
    method_scores["TRACE-no-structure"] = trace_no_structure_scores.tolist()
    method_scores["TRACE-no-temporal"] = trace_no_temporal_scores.tolist()
    method_scores["TRACE-struct-temp-only"] = trace_struct_temp_only_scores.tolist()
    method_scores["Graph-LR-full"] = graph_full_scores.tolist()
    if external_semantic_scores is not None:
        method_scores["External-semantic-LR"] = external_semantic_scores.tolist()
    if args.write_pair_scores:
        score_iter = zip(
            pair_score_rows,
            semantic_lr_scores,
            trace_scores,
            trace_no_structure_scores,
            trace_no_temporal_scores,
            trace_struct_temp_only_scores,
            graph_full_scores,
        )
        if external_semantic_scores is not None:
            score_iter = zip(
                pair_score_rows,
                semantic_lr_scores,
                trace_scores,
                trace_no_structure_scores,
                trace_no_temporal_scores,
                trace_struct_temp_only_scores,
                graph_full_scores,
                external_semantic_scores,
        )
        for packed in score_iter:
            if external_semantic_scores is None:
                row, sem_score, trace_score, no_struct, no_temp, st_only, graph_full = packed
                external_sem_score = None
            else:
                row, sem_score, trace_score, no_struct, no_temp, st_only, graph_full, external_sem_score = packed
            row["trace_semantic"] = float(sem_score)
            row["trace"] = float(trace_score)
            row["trace_no_structure"] = float(no_struct)
            row["trace_no_temporal"] = float(no_temp)
            row["trace_struct_temp_only"] = float(st_only)
            row["graph_lr_full"] = float(graph_full)
            if external_sem_score is not None:
                row["external_semantic_lr"] = float(external_sem_score)

    scoring_elapsed = time.time() - scoring_start
    print(f"[7/8] Scoring completed in {scoring_elapsed:.2f}s ({scoring_elapsed/len(test_pairs):.4f}s per test pair)", flush=True)
    print("[8/8] Evaluating and writing outputs", flush=True)
    rows = evaluate_by_types(labels, types, method_scores)
    for row in rows:
        print(row, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DATA.mkdir(parents=True, exist_ok=True)
    suffix = f"locomo_{args.task}_{args.protocol}_{args.granularity}_{args.structure_score}_seed{args.seed}_{args.split_mode}"
    write_csv(OUT_DIR / "locomo_ood_detection_results.csv", rows)
    write_csv(OUT_DIR / f"{suffix}_results.csv", rows)
    # Write uncertainty results
    unc_rows = [
        {
            "method": "GARDEN-UQ",
            **evaluate_by_types(labels, types, {"GARDEN-UQ": test_mc_mean.tolist()})[0],
            "mean_variance": float(np.mean(test_mc_var)),
            "mean_entropy": float(np.mean(test_mc_entropy)),
            "test_pairs": len(test_pairs),
        }
    ]
    write_csv(OUT_DIR / f"{suffix}_uncertainty_results.csv", unc_rows)
    trace_incremental_name = "TRACE-AKA" if args.protocol == "prefix_acquisition" else "TRACE"
    incremental_methods = {
        "GARDEN": method_scores["GARDEN"],
        trace_incremental_name: method_scores["TRACE"],
    }
    incremental_val_scores = {
        "GARDEN": garden_score_fn(aca_features),
        trace_incremental_name: lr_score(lr_trace, aca_features),
    }
    inc_rows = incremental_ood_simulation(
        incremental_methods, np.asarray(labels), list(range(len(labels))),
        validation_scores=incremental_val_scores,
        validation_labels=val_labels,
        batch_size=max(50, len(labels) // 20), max_window=1000,
    )
    write_csv(OUT_DIR / f"{suffix}_incremental_results.csv", inc_rows)
    config = vars(args)
    config["tasks"] = tasks
    config["scenes"] = len(scene_records)
    config["queries"] = len(query_records)
    config["nodes"] = int(sum(len(r["nodes"]) for r in scene_records))
    config["protocol"] = args.protocol
    config["prefix_session"] = prefix_session
    config["query_label_counts"] = dict(label_counts)
    config["pairs"] = len(pairs)
    config["val_pairs"] = len(val_pairs)
    config["test_pairs"] = len(test_pairs)
    config["pair_type_counts"] = dict(Counter(t for _, _, t in pairs))
    config["qrel_audit"] = qrel_audit
    config["weights"] = list(map(float, weights))
    config["weights_no_struct"] = list(map(float, weights_no_struct))
    config["weights_no_nbr"] = list(map(float, weights_no_nbr))
    config["component_normalizer_mean"] = list(map(float, normalizer[0]))
    config["component_normalizer_std"] = list(map(float, normalizer[1]))
    config["lr_feature_names"] = feature_names()
    config["semantic_lr_feature_indices"] = SEMANTIC_FEATURE_INDICES
    config["neighbor_lr_feature_indices"] = NEIGHBOR_FEATURE_INDICES
    config["structure_lr_feature_indices"] = STRUCTURE_FEATURE_INDICES
    config["temporal_lr_feature_indices"] = TEMPORAL_FEATURE_INDICES
    config["graph_temp_feature_indices"] = GRAPH_TEMP_FEATURE_INDICES
    config["trace_feature_indices"] = TRACE_FEATURE_INDICES
    config["trace_no_structure_feature_indices"] = TRACE_NO_STRUCTURE_INDICES
    config["trace_no_temporal_feature_indices"] = TRACE_NO_TEMPORAL_INDICES
    config["trace_struct_temp_only_feature_indices"] = TRACE_STRUCT_TEMP_ONLY_INDICES
    config["repair_feature_indices"] = REPAIR_FEATURE_INDICES
    config["garden_selector"] = garden_selection["key"]
    config["garden_selector_label"] = garden_selection["label"]
    config["garden_selection_margin"] = selection_margin
    config["garden_selected_feature_indices"] = garden_selection["feature_indices"]
    config["garden_candidate_metrics"] = garden_candidate_metrics
    config["garden_evidence_union_semantic_head_indices"] = None
    config["garden_evidence_union_boundary_head_indices"] = None
    config["garden_evidence_union_external_head_indices"] = None
    config["garden_evidence_margin_specs"] = None
    if args.protocol == "prefix_acquisition":
        config["external_nodes"] = int(sum(len(r["nodes"]) for r in external_records))
        config["acquisition_feature_names"] = acquisition_feature_names()
        config["acquisition_semantic_feature_indices"] = ACQ_SEMANTIC_INDICES
        config["acquisition_external_semantic_feature_indices"] = ACQ_EXTERNAL_SEMANTIC_INDICES
        config["acquisition_trace_feature_indices"] = ACQ_AKA_INDICES
        config["acquisition_no_external_feature_indices"] = ACQ_AKA_NO_EXTERNAL_INDICES
        config["acquisition_no_temporal_feature_indices"] = ACQ_AKA_NO_TEMPORAL_INDICES
        config["acquisition_no_structure_feature_indices"] = ACQ_AKA_NO_STRUCTURE_INDICES
        config["acquisition_external_only_feature_indices"] = ACQ_AKA_EXTERNAL_ONLY_INDICES
    config["method_budget_note"] = (
        "TRACE and TRACE-semantic use the same LoCoMo query-graph pairs, scene/query split, encoder, "
        "StandardScaler, balanced logistic regression calibrator, and test pairs; they differ only in "
        "whether hierarchical structure and temporal consistency features are exposed."
    )
    if args.protocol == "prefix_acquisition":
        config["method_budget_note"] = (
            "TRACE-AKA and TRACE-semantic use the same LoCoMo prefix-memory pairs, external candidate pool, "
            "encoder, top-k budget, scene/query split, StandardScaler, balanced logistic regression calibrator, "
            "and test pairs; the acquisition-aware method exposes external evidence gain plus structural and "
            "temporal consistency, while TRACE-semantic only sees current-memory semantic features."
        )
    config["elapsed_seconds"] = time.time() - start
    write_text_replace(OUT_DIR / f"{suffix}_config.json", json.dumps(config, indent=2))
    if args.write_pair_scores:
        write_csv(OUT_DIR / f"{suffix}_pair_scores.csv", pair_score_rows)
    if args.promote:
        promoted_csv = TEX_DATA / f"{suffix}_results.csv"
        promoted_json = TEX_DATA / f"{suffix}_config.json"
        write_csv(promoted_csv, rows)
        write_text_replace(promoted_json, json.dumps(config, indent=2))
        write_csv(TEX_DATA / f"{suffix}_incremental_results.csv", inc_rows)
        write_csv(TEX_DATA / f"{suffix}_uncertainty_results.csv", unc_rows)
        print(f"Promoted full LoCoMo run to {promoted_csv} and {promoted_json}", flush=True)
    print(f"Elapsed seconds: {config['elapsed_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
