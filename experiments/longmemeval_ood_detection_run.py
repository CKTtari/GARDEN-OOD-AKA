import argparse
import csv
import json
import math
import random
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def fit_knn_query_baseline(query_embs, labels, val_indices, k):
    train_idx = sorted(i for i in val_indices if int(labels[i]) == 0)
    if len(train_idx) < 2:
        raise ValueError("KNN baseline needs at least two validation ID examples.")
    n_neighbors = max(1, min(k, len(train_idx)))
    model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    model.fit(query_embs[train_idx])
    return model


def knn_query_scores(model, query_embs):
    distances, _ = model.kneighbors(query_embs)
    return distances.mean(axis=1)


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "longmemeval_cleaned_hf" / "longmemeval_s_cleaned.json"
PROCESSED_DIR = ROOT / "data" / "processed" / "longmemeval_s"
OUT_DIR = ROOT / "results"
TEX_DATA = ROOT / "results"


def normalize_text(text):
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def session_text(session):
    turns = []
    for turn in session:
        role = normalize_text(turn.get("role", ""))
        content = normalize_text(turn.get("content", ""))
        if content:
            turns.append(f"{role}: {content}" if role else content)
    return " ".join(turns)


def iter_json_array(path, chunk_size=1 << 20):
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buffer = ""
        pos = 0
        eof = False
        started = False
        while True:
            if pos > 0:
                buffer = buffer[pos:]
                pos = 0
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if not started:
                    if pos < len(buffer):
                        if buffer[pos] != "[":
                            raise ValueError(f"Expected JSON array at start of {path}")
                        pos += 1
                        started = True
                        break
                elif pos < len(buffer):
                    if buffer[pos] == ",":
                        pos += 1
                        break
                    if buffer[pos] == "]":
                        return
                    break
                if eof:
                    raise ValueError(f"Unexpected end of JSON array in {path}")
                chunk = f.read(chunk_size)
                if chunk:
                    buffer += chunk
                else:
                    eof = True
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                try:
                    obj, end = decoder.raw_decode(buffer, pos)
                    pos = end
                    yield obj
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    chunk = f.read(chunk_size)
                    if chunk:
                        buffer += chunk
                    else:
                        eof = True


def iter_examples(limit=None):
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing dataset file: {RAW_PATH}")
    count = 0
    for example in iter_json_array(RAW_PATH):
        yield example
        count += 1
        if limit is not None and count >= limit:
            return
    if count == 0:
        raise ValueError("LongMemEval cleaned file must be a non-empty JSON list.")


def load_examples(limit=None):
    data = list(iter_examples(limit))
    if not data:
        raise ValueError("LongMemEval cleaned file must be a non-empty JSON list.")
    return data


def parse_memory_date(text):
    if not text:
        return None
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported date format: {text}")


def days_between(a, b):
    if a is None or b is None:
        return 0.0
    return abs((a - b).total_seconds()) / 86400.0


def add_node(nodes, qid, sid, node_kind, date_text, text, session_position, turn_position=None):
    node_idx = len(nodes)
    suffix = f"session_{session_position}" if turn_position is None else f"session_{session_position}::turn_{turn_position}"
    nodes.append(
        {
            "node_id": f"{qid}::{sid}::{node_kind}_{suffix}",
            "session_id": sid,
            "node_kind": node_kind,
            "date": date_text,
            "timestamp": parse_memory_date(date_text),
            "text": text,
            "position": node_idx,
            "session_position": session_position,
            "turn_position": -1 if turn_position is None else turn_position,
        }
    )
    return node_idx


def build_memory_record(example, max_sessions=None, granularity="turn"):
    qid = example["question_id"]
    question = normalize_text(example["question"])
    question_dt = parse_memory_date(example.get("question_date", ""))
    answer_ids = set(example.get("answer_session_ids") or [])
    sessions = example.get("haystack_sessions") or []
    session_ids = example.get("haystack_session_ids") or []
    dates = example.get("haystack_dates") or []
    if max_sessions is not None:
        sessions = sessions[:max_sessions]
        session_ids = session_ids[:max_sessions]
        dates = dates[:max_sessions]
    nodes = []
    answer_node_indices = []
    session_summary_indices = []
    session_turn_indices = []
    for idx, sess in enumerate(sessions):
        sid = session_ids[idx] if idx < len(session_ids) else f"{qid}_session_{idx}"
        date_text = dates[idx] if idx < len(dates) else ""
        if granularity == "session":
            text = session_text(sess)
            if not text:
                continue
            node_idx = add_node(nodes, qid, sid, "session", date_text, text, idx)
            session_summary_indices.append(node_idx)
            session_turn_indices.append([])
            if sid in answer_ids:
                answer_node_indices.append(node_idx)
        elif granularity == "turn":
            turn_indices = []
            for turn_idx, turn in enumerate(sess):
                content = normalize_text(turn.get("content", ""))
                if not content:
                    continue
                role = normalize_text(turn.get("role", ""))
                node_idx = add_node(nodes, qid, sid, "turn", date_text, f"{role}: {content}" if role else content, idx, turn_idx)
                turn_indices.append(node_idx)
                if sid in answer_ids:
                    answer_node_indices.append(node_idx)
            session_turn_indices.append(turn_indices)
        elif granularity == "hybrid":
            text = session_text(sess)
            turn_indices = []
            summary_idx = None
            if text:
                summary_idx = add_node(nodes, qid, sid, "session", date_text, text, idx)
                session_summary_indices.append(summary_idx)
                if sid in answer_ids:
                    answer_node_indices.append(summary_idx)
            for turn_idx, turn in enumerate(sess):
                content = normalize_text(turn.get("content", ""))
                if not content:
                    continue
                role = normalize_text(turn.get("role", ""))
                node_idx = add_node(nodes, qid, sid, "turn", date_text, f"{role}: {content}" if role else content, idx, turn_idx)
                turn_indices.append(node_idx)
                if sid in answer_ids:
                    answer_node_indices.append(node_idx)
            session_turn_indices.append(turn_indices)
        else:
            raise ValueError(f"Unknown granularity: {granularity}")
    if len(nodes) < 2:
        raise ValueError(f"Example {qid} has fewer than two non-empty sessions.")
    graph = nx.DiGraph()
    for idx, node in enumerate(nodes):
        graph.add_node(idx, **node)
    if granularity in {"session", "turn"}:
        for idx in range(len(nodes) - 1):
            graph.add_edge(idx, idx + 1, rel="temporal_next")
    if granularity == "hybrid":
        for idx in range(len(session_summary_indices) - 1):
            graph.add_edge(session_summary_indices[idx], session_summary_indices[idx + 1], rel="session_next")
        for turn_indices in session_turn_indices:
            for pos in range(len(turn_indices) - 1):
                graph.add_edge(turn_indices[pos], turn_indices[pos + 1], rel="turn_next")
        session_idx_iter = iter(session_summary_indices)
        current_summary = next(session_idx_iter, None)
        current_session_pos = graph.nodes[current_summary]["session_position"] if current_summary is not None else None
        for turn_indices in session_turn_indices:
            session_pos = graph.nodes[turn_indices[0]]["session_position"] if turn_indices else None
            while current_summary is not None and current_session_pos is not None and session_pos is not None and current_session_pos < session_pos:
                current_summary = next(session_idx_iter, None)
                current_session_pos = graph.nodes[current_summary]["session_position"] if current_summary is not None else None
            if current_summary is not None and current_session_pos == session_pos:
                for t in turn_indices:
                    graph.add_edge(current_summary, t, rel="contains")
                    graph.add_edge(t, current_summary, rel="belongs_to")
    add_keyword_bridge_edges(graph, nodes)
    return {
        "question_id": qid,
        "question": question,
        "question_date": example.get("question_date", ""),
        "question_timestamp": question_dt,
        "answer": normalize_text(example.get("answer", "")),
        "question_type": example.get("question_type", ""),
        "nodes": nodes,
        "answer_node_indices": answer_node_indices,
        "graph": graph,
    }


def content_tokens(text):
    stop = {
        "the", "and", "for", "that", "with", "this", "you", "your", "are", "was",
        "were", "have", "has", "had", "what", "when", "where", "which", "who",
        "why", "how", "can", "could", "would", "should", "about", "from", "into",
        "there", "their", "they", "them", "then", "than", "also", "just", "like",
        "assistant", "user", "need", "want", "know", "think", "because", "been",
    }
    toks = []
    cur = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if len(cur) >= 4:
                tok = "".join(cur)
                if tok not in stop:
                    toks.append(tok)
            cur = []
    if len(cur) >= 4:
        tok = "".join(cur)
        if tok not in stop:
            toks.append(tok)
    return set(toks)


def add_keyword_bridge_edges(graph, nodes, max_edges_per_node=3):
    token_sets = [content_tokens(n["text"]) for n in nodes]
    inv = {}
    for idx, toks in enumerate(token_sets):
        for tok in toks:
            inv.setdefault(tok, []).append(idx)
    candidates = [Counter() for _ in nodes]
    for idxs in inv.values():
        if len(idxs) < 2 or len(idxs) > 30:
            continue
        for i in idxs:
            for j in idxs:
                if i != j:
                    candidates[i][j] += 1
    for i, ctr in enumerate(candidates):
        for j, overlap in ctr.most_common(max_edges_per_node):
            if overlap >= 2 and not graph.has_edge(i, j):
                graph.add_edge(i, j, rel="keyword_bridge", weight=float(overlap))


def encode_texts(model, texts, batch_size):
    n = len(texts)
    if hasattr(model, "get_embedding_dimension"):
        dim = model.get_embedding_dimension()
    else:
        dim = model.get_sentence_embedding_dimension()
    out = np.empty((n, dim), dtype=np.float32)
    total_batches = max(1, (n + batch_size - 1) // batch_size)
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        emb = model.encode(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        out[i:i + len(batch)] = emb.astype(np.float32)
        del emb
        batch_no = i // batch_size + 1
        if batch_no == total_batches or batch_no % 25 == 0:
            print(f"  encoded {min(i + len(batch), n)}/{n} texts", flush=True)
    return out


def mean_pool(emb):
    if len(emb) == 0:
        raise ValueError("Cannot pool empty embedding matrix.")
    return emb.mean(axis=0)


def graph_neighbor_embeddings(record, node_emb):
    graph = record["graph"]
    out = np.zeros_like(node_emb)
    for i in range(len(node_emb)):
        neigh = set(graph.predecessors(i)) | set(graph.successors(i)) | {i}
        out[i] = node_emb[list(neigh)].mean(axis=0)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def graph_support_dispersion(record, sims, anchors, cutoff):
    if len(sims) <= 1:
        return 1.0
    positions = np.asarray([n["position"] for n in record["nodes"]], dtype=np.float32)
    top = np.asarray(list(dict.fromkeys(anchors)), dtype=np.int64)
    top_positions = positions[top]
    top_span = (float(top_positions.max() - top_positions.min()) / max(float(len(sims) - 1), 1.0)) if len(top_positions) else 1.0
    shifted = sims - float(np.max(sims))
    weights = np.exp(shifted / 0.05)
    weights = weights / max(float(weights.sum()), 1e-12)
    center = float((weights * positions).sum())
    variance = float((weights * ((positions - center) ** 2)).sum())
    max_variance = max(((len(sims) - 1) ** 2) / 4.0, 1.0)
    dispersion = min(variance / max_variance, 1.0)
    return 0.5 * dispersion + 0.5 * top_span


def padded_top_mean(values, k):
    if k <= 0:
        raise ValueError("k must be positive.")
    if len(values) == 0:
        return 0.0
    vals = np.sort(np.asarray(values, dtype=np.float32))[-k:]
    return float(vals.sum() / float(k))


def filter_graph_by_policy(graph, policy):
    if policy == "typed" or policy is None:
        return graph.to_undirected(as_view=True)
    g = nx.Graph()
    g.add_nodes_from(graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        rel = data.get("rel", "")
        is_temporal = rel in {"temporal_next", "session_next", "turn_next"}
        is_relation = rel in {"contains", "belongs_to", "keyword_bridge"}
        if policy == "untyped":
            g.add_edge(u, v, **data)
        elif policy == "temporal_only" and is_temporal:
            g.add_edge(u, v, **data)
        elif policy == "relation_only" and is_relation:
            g.add_edge(u, v, **data)
    return g


def filtered_graph_for_record(record, policy):
    cache = record.setdefault("_filtered_graph_cache", {})
    cache_key = "typed" if policy is None else policy
    if cache_key not in cache:
        cache[cache_key] = filter_graph_by_policy(record["graph"], policy)
    return cache[cache_key]


def token_inverted_index_for_record(record):
    if "_token_inverted_index" in record:
        return record["_token_inverted_index"]
    inv = {}
    total = len(record["nodes"])
    for idx, node in enumerate(record["nodes"]):
        for tok in content_tokens(node["text"]):
            inv.setdefault(tok, []).append(idx)
        if total >= 50000 and ((idx + 1) % 25000 == 0 or idx + 1 == total):
            print(f"  token index {record.get('question_id', 'graph')} {idx + 1}/{total}", flush=True)
    record["_token_inverted_index"] = inv
    return inv


def token_coverage_features(record, query_tokens, top_k):
    if not query_tokens:
        return 0.0, 0.0
    inv = token_inverted_index_for_record(record)
    counts = Counter()
    for tok in query_tokens:
        for node_idx in inv.get(tok, []):
            counts[node_idx] += 1
    if not counts:
        return 0.0, 0.0
    denom = float(len(query_tokens))
    coverages = [count / denom for count in counts.values()]
    top = sorted(coverages, reverse=True)[: max(1, top_k)]
    return float(top[0]), float(sum(top) / float(max(1, top_k)))


def graph_locality_gap(record, sims, anchors, radius, top_k, edge_policy="typed"):
    if len(sims) <= 1:
        return 0.0
    sim01 = np.clip((np.asarray(sims, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    k = max(1, min(top_k, len(sim01)))
    global_support = padded_top_mean(sim01, k)
    graph = filtered_graph_for_record(record, edge_policy)
    best_local = 0.0
    for anchor in dict.fromkeys(anchors):
        if anchor not in graph:
            continue
        nearby = list(nx.single_source_shortest_path_length(graph, anchor, cutoff=radius).keys())
        local_support = padded_top_mean(sim01[nearby], k)
        best_local = max(best_local, local_support)
    return float(max(0.0, global_support - best_local))


def graph_locality_absence(record, sims, anchors, radius, top_k, edge_policy="typed"):
    if len(sims) <= 1:
        return 1.0
    sim01 = np.clip((np.asarray(sims, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    k = max(1, min(top_k, len(sim01)))
    graph = filtered_graph_for_record(record, edge_policy)
    best_local = 0.0
    for anchor in dict.fromkeys(anchors):
        if anchor not in graph:
            continue
        nearby = list(nx.single_source_shortest_path_length(graph, anchor, cutoff=radius).keys())
        local_support = padded_top_mean(sim01[nearby], k)
        best_local = max(best_local, local_support)
    return float(1.0 - best_local)


def graph_reachable_frontier_support(record, sims, anchors, radius, top_k, edge_policy="typed"):
    if radius <= 0:
        raise ValueError("radius must be positive for reachable-frontier support.")
    if len(sims) == 0:
        raise ValueError("reachable-frontier support requires at least one graph node.")
    sim01 = np.clip((np.asarray(sims, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    k = max(1, min(top_k, len(sim01)))
    graph = filtered_graph_for_record(record, edge_policy)
    anchors_unique = []
    for anchor in anchors:
        anchor = int(anchor)
        if 0 <= anchor < len(sim01) and anchor not in anchors_unique:
            anchors_unique.append(anchor)
    anchor_set = set(anchors_unique)
    frontier = set()
    for anchor in anchors_unique:
        if anchor not in graph:
            continue
        lengths = nx.single_source_shortest_path_length(graph, anchor, cutoff=radius)
        for node, distance in lengths.items():
            node = int(node)
            if distance <= 0 or node in anchor_set or node < 0 or node >= len(sim01):
                continue
            frontier.add(node)

    global_topk = padded_top_mean(sim01, k)
    if not frontier:
        return {
            "global_topk_support": float(global_topk),
            "frontier_topk_support": 0.0,
            "frontier_max_support": 0.0,
            "frontier_deficit": float(global_topk),
            "frontier_size": 0,
        }

    frontier_values = sim01[np.fromiter(frontier, dtype=np.int64)]
    frontier_topk = padded_top_mean(frontier_values, k)
    frontier_max = float(np.max(frontier_values))
    return {
        "global_topk_support": float(global_topk),
        "frontier_topk_support": float(frontier_topk),
        "frontier_max_support": frontier_max,
        "frontier_deficit": float(max(0.0, global_topk - frontier_topk)),
        "frontier_size": int(len(frontier)),
    }


def graph_structure_score(record, sims, anchors, cutoff, anchor_k, mode, edge_policy="typed"):
    if mode == "dispersion":
        return graph_support_dispersion(record, sims, anchors, cutoff)
    if mode == "local_gap":
        return graph_locality_gap(record, sims, anchors, cutoff, anchor_k, edge_policy)
    if mode == "local_absence":
        return graph_locality_absence(record, sims, anchors, cutoff, anchor_k, edge_policy)
    if mode == "hybrid":
        return 0.5 * graph_support_dispersion(record, sims, anchors, cutoff) + 0.5 * graph_locality_gap(
            record, sims, anchors, cutoff, anchor_k, edge_policy
        )
    raise ValueError(f"Unknown structure score: {mode}")


def fit_component_normalizer(components):
    mean = components.mean(axis=0)
    std = components.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_components(components, normalizer):
    mean, std = normalizer
    return (components - mean) / std


def fpr_at_95_tpr(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return float(np.min(fpr[mask]))


def energy_score(query_emb, node_emb, temperature):
    sims = node_emb @ query_emb
    x = sims / temperature
    x_max = np.max(x)
    return float(-(x_max + np.log(np.exp(x - x_max).sum())))


def mahalanobis_fit(graph_embs):
    lw = LedoitWolf().fit(graph_embs)
    return lw.location_, lw.precision_


def mahalanobis_score(query_emb, mean, precision):
    diff = query_emb - mean
    return float(diff @ precision @ diff.T)


def gnn_msp_score(query_emb, nbr_emb):
    sims = nbr_emb @ query_emb
    exps = np.exp(sims - np.max(sims))
    probs = exps / exps.sum()
    return float(1.0 - np.max(probs))


def gnnsafe_energy_score(query_emb, node_emb, record, temperature, edge_policy="typed", steps=2, alpha=0.85):
    sims = np.asarray(node_emb @ query_emb, dtype=np.float32)
    if len(sims) == 0:
        return 0.0
    graph = filter_graph_by_policy(record["graph"], edge_policy)
    propagated = sims.copy()
    restart = max(0.0, min(float(alpha), 1.0))
    for _ in range(max(int(steps), 0)):
        smoothed = propagated.copy()
        for node in range(len(propagated)):
            if node not in graph:
                continue
            neigh = list(graph.neighbors(node))
            if neigh:
                smoothed[node] = float((propagated[node] + propagated[neigh].sum()) / (len(neigh) + 1.0))
        propagated = restart * sims + (1.0 - restart) * smoothed
    logits = propagated / max(float(temperature), 1e-6)
    logits_max = float(np.max(logits))
    return float(-(logits_max + np.log(np.exp(logits - logits_max).sum())))


def garden_components(query_emb, node_emb, nbr_emb, record, anchors, cutoff, anchor_k, temperature, structure_score, edge_policy="typed"):
    sims = node_emb @ query_emb
    e_sem = energy_score(query_emb, node_emb, temperature)
    e_nbr = energy_score(query_emb, nbr_emb, temperature)
    d_norm = graph_structure_score(record, sims, anchors, cutoff, anchor_k, structure_score, edge_policy)
    return np.asarray([e_sem, d_norm, e_nbr], dtype=np.float32)


def retrieval_features(query_record, graph_record, query_emb, node_emb, nbr_emb, anchors, temperature, structure_score, cutoff, anchor_k):
    sims = node_emb @ query_emb
    nbr_sims = nbr_emb @ query_emb
    sim01 = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
    q_tokens = content_tokens(query_record["question"])
    max_token_coverage, topk_token_coverage = token_coverage_features(graph_record, q_tokens, anchor_k)
    qdt = query_record.get("question_timestamp")
    top_nodes = list(dict.fromkeys(anchors))
    top_dates = [graph_record["nodes"][i].get("timestamp") for i in top_nodes]
    date_gaps = [days_between(qdt, dt) for dt in top_dates if dt is not None]
    if date_gaps:
        min_date_gap = min(date_gaps)
        mean_date_gap = sum(date_gaps) / len(date_gaps)
    else:
        min_date_gap = 0.0
        mean_date_gap = 0.0
    graph = filtered_graph_for_record(graph_record, "typed")
    top_component_edges = 0
    for pos, i in enumerate(top_nodes):
        for j in top_nodes[pos + 1 :]:
            if graph.has_edge(i, j):
                top_component_edges += 1
    possible = max(len(top_nodes) * (len(top_nodes) - 1) / 2.0, 1.0)
    top_edge_density = top_component_edges / possible
    return np.asarray(
        [
            energy_score(query_emb, node_emb, temperature),
            energy_score(query_emb, nbr_emb, temperature),
            gnn_msp_score(query_emb, nbr_emb),
            graph_structure_score(graph_record, sims, anchors, cutoff, anchor_k, structure_score),
            float(np.max(sims)),
            float(np.mean(np.sort(sims)[-min(anchor_k, len(sims)) :])),
            float(np.std(np.sort(sims)[-min(anchor_k, len(sims)) :])),
            float(np.max(nbr_sims)),
            max_token_coverage,
            topk_token_coverage,
            float(math.log1p(min_date_gap)),
            float(math.log1p(mean_date_gap)),
            float(top_edge_density),
            float(np.mean(sim01[top_nodes]) if top_nodes else 0.0),
        ],
        dtype=np.float32,
    )


SEMANTIC_FEATURE_INDICES = [0, 4, 5, 6, 8, 9, 13]
NEIGHBOR_FEATURE_INDICES = [1, 2, 7]
STRUCTURE_FEATURE_INDICES = [3, 12]
TEMPORAL_FEATURE_INDICES = [10, 11]
GRAPH_TEMP_FEATURE_INDICES = NEIGHBOR_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES
TRACE_FEATURE_INDICES = SEMANTIC_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES
TRACE_NO_STRUCTURE_INDICES = SEMANTIC_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES
TRACE_NO_TEMPORAL_INDICES = SEMANTIC_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES
TRACE_STRUCT_TEMP_ONLY_INDICES = STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES

ACQ_MEMORY_INDICES = list(range(14))
ACQ_EXTERNAL_INDICES = list(range(14, 28))
ACQ_GAIN_INDICES = list(range(28, 34))
ACQ_ENERGY_GAIN_INDICES = [28]
ACQ_SEMANTIC_GAIN_INDICES = [29, 30, 31]
ACQ_GRAPH_GAIN_INDICES = [32]
ACQ_TEMPORAL_GAIN_INDICES = [33]
ACQ_EXTERNAL_SEMANTIC_INDICES = [14 + i for i in SEMANTIC_FEATURE_INDICES]
ACQ_TRACE_AKA_INDICES = TRACE_FEATURE_INDICES + ACQ_GAIN_INDICES
ACQ_SEMANTIC_AG_INDICES = SEMANTIC_FEATURE_INDICES + [28, 29, 30, 31]


ACQ_BOUNDARY_CONTRAST_FEATURE_NAMES = [
    "boundary_max_sim_gain_x_memory_structure",
    "boundary_topk_gain_x_memory_structure",
    "boundary_token_gain_x_memory_structure",
    "boundary_max_sim_gain_x_structure_gain",
    "boundary_topk_gain_x_structure_gain",
    "boundary_token_gain_x_structure_gain",
    "boundary_max_sim_gain_x_temporal_gain",
    "boundary_topk_gain_x_temporal_gain",
    "boundary_max_sim_gain_x_low_memory_edge_density",
    "boundary_topk_gain_x_low_memory_edge_density",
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
        "acquisition_structure_gain",
        "acquisition_temporal_gain",
    ]


def acquisition_boundary_contrast_feature_names():
    return list(ACQ_BOUNDARY_CONTRAST_FEATURE_NAMES)


def acquisition_boundary_contrast_feature_indices(raw_width):
    raw_width = int(raw_width)
    return list(range(raw_width, raw_width + len(ACQ_BOUNDARY_CONTRAST_FEATURE_NAMES)))


def augment_acquisition_boundary_contrast(acq_features):
    acq_features = np.asarray(acq_features, dtype=np.float32)
    was_vector = acq_features.ndim == 1
    if was_vector:
        acq_features = acq_features.reshape(1, -1)
    if acq_features.ndim != 2:
        raise ValueError("Acquisition features must be a vector or matrix.")
    if acq_features.shape[1] < 34:
        raise ValueError(
            "Boundary contrast augmentation requires the 34-column memory/external/gain acquisition dictionary."
        )
    memory_structure_gap = acq_features[:, 3]
    memory_edge_density = np.clip(acq_features[:, 12], 0.0, 1.0)
    low_memory_edge_density = 1.0 - memory_edge_density
    max_sim_gain = acq_features[:, 29]
    topk_gain = acq_features[:, 30]
    token_gain = acq_features[:, 31]
    structure_gain = acq_features[:, 32]
    temporal_gain = acq_features[:, 33]
    contrast = np.column_stack(
        [
            max_sim_gain * memory_structure_gap,
            topk_gain * memory_structure_gap,
            token_gain * memory_structure_gap,
            max_sim_gain * structure_gain,
            topk_gain * structure_gain,
            token_gain * structure_gain,
            max_sim_gain * temporal_gain,
            topk_gain * temporal_gain,
            max_sim_gain * low_memory_edge_density,
            topk_gain * low_memory_edge_density,
        ]
    ).astype(np.float32)
    augmented = np.hstack([acq_features, contrast])
    return augmented[0] if was_vector else augmented


def acquisition_features(memory_feats, external_feats):
    memory_feats = np.asarray(memory_feats, dtype=np.float32)
    external_feats = np.asarray(external_feats, dtype=np.float32)
    energy_gain = float(memory_feats[0] - external_feats[0])
    max_sim_gain = float(external_feats[4] - memory_feats[4])
    topk_gain = float(external_feats[5] - memory_feats[5])
    token_gain = float(external_feats[9] - memory_feats[9])
    structure_gain = float(memory_feats[3] - external_feats[3])
    temporal_gain = float(memory_feats[11] - external_feats[11])
    return np.concatenate(
        [
            memory_feats,
            external_feats,
            np.asarray(
                [energy_gain, max_sim_gain, topk_gain, token_gain, structure_gain, temporal_gain],
                dtype=np.float32,
            ),
        ]
    )


def fit_lr_detector(features, labels, indices=None):
    x = features[:, indices] if indices is not None else features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
    clf.fit(x_scaled, labels)
    return scaler, clf, indices


def lr_score(model, features):
    scaler, clf, indices = model
    x = features[:, indices] if indices is not None else features
    return clf.predict_proba(scaler.transform(x))[:, 1]


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_feature_normalizer(features):
    features = np.asarray(features, dtype=np.float32)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def gap_z(values, normalizer, idx, high_is_gap=True):
    mean, std = normalizer
    z = (np.asarray(values, dtype=np.float32) - mean[idx]) / std[idx]
    return z if high_is_gap else -z


def multiplicative_trace_scores(features, normalizer):
    features = np.asarray(features, dtype=np.float32)
    semantic_support = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(features[:, 0], normalizer, 0, False),
                    gap_z(features[:, 4], normalizer, 4, True),
                    gap_z(features[:, 5], normalizer, 5, True),
                    gap_z(features[:, 9], normalizer, 9, True),
                    gap_z(features[:, 13], normalizer, 13, True),
                ]
            ),
            axis=0,
        )
    )
    structure_gap = sigmoid(
        0.7 * gap_z(features[:, 3], normalizer, 3, True) + 0.3 * gap_z(features[:, 12], normalizer, 12, False)
    )
    temporal_gap = sigmoid(gap_z(features[:, 11], normalizer, 11, True))
    reachability_gap = 0.5 * structure_gap + 0.5 * temporal_gap
    return semantic_support * reachability_gap


def multiplicative_aka_scores(acq_features, normalizer):
    acq_features = np.asarray(acq_features, dtype=np.float32)
    external_support = sigmoid(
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
        )
    )
    acquisition_gain = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(acq_features[:, 29], normalizer, 29, True),
                    gap_z(acq_features[:, 30], normalizer, 30, True),
                    gap_z(acq_features[:, 31], normalizer, 31, True),
                ]
            ),
            axis=0,
        )
    )
    reachability_gap = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(acq_features[:, 3], normalizer, 3, True),
                    gap_z(acq_features[:, 11], normalizer, 11, True),
                    gap_z(acq_features[:, 32], normalizer, 32, True),
                    gap_z(acq_features[:, 33], normalizer, 33, True),
                ]
            ),
            axis=0,
        )
    )
    return external_support * acquisition_gain * reachability_gap


def garden_score(query_emb, node_emb, nbr_emb, record, anchors, cutoff, anchor_k, temperature, structure_score, weights, normalizer, edge_policy="typed"):
    components = garden_components(query_emb, node_emb, nbr_emb, record, anchors, cutoff, anchor_k, temperature, structure_score, edge_policy)
    components = normalize_components(components, normalizer)
    return float(components @ np.asarray(weights, dtype=np.float32))


def query_graph_semantic_support(query_embs, node_embs, top_k):
    n = len(query_embs)
    out = np.zeros((n, n), dtype=np.float32)
    for qi, qe in enumerate(query_embs):
        for gi, nodes in enumerate(node_embs):
            sims = nodes @ qe
            out[qi, gi] = padded_top_mean(sims, min(top_k, len(sims)))
    return out


def make_pairs(records, graph_embs, query_embs, node_embs, seed, pairs_per_record, close_threshold, far_threshold, hard_top_k):
    rng = random.Random(seed)
    n = len(records)
    graph_matrix = np.vstack(graph_embs)
    sim = graph_matrix @ graph_matrix.T
    support = query_graph_semantic_support(query_embs, node_embs, hard_top_k)
    pairs = []
    for i in range(n):
        pairs.append((i, i, "id"))
        others = [j for j in range(n) if j != i]
        close = [j for j in others if support[i, j] >= close_threshold]
        far = [j for j in others if sim[i, j] <= far_threshold]
        if len(close) < pairs_per_record:
            ranked = sorted(others, key=lambda j: support[i, j], reverse=True)
            close = ranked[: max(pairs_per_record, len(close))]
        if len(far) < pairs_per_record:
            ranked = sorted(others, key=lambda j: sim[i, j])
            far = ranked[: max(pairs_per_record, len(far))]
        for j in rng.sample(close, min(pairs_per_record, len(close))):
            pairs.append((i, j, "joint_ood"))
        for j in rng.sample(far, min(pairs_per_record, len(far))):
            pairs.append((i, j, "semantic_ood"))
    return pairs


def choose_weights(y_val, components, fixed_zero=None):
    fixed_zero = set(fixed_zero or [])
    best = None
    candidates = []
    for a in np.linspace(0.1, 0.8, 8):
        for b in np.linspace(0.1, 0.8, 8):
            c = 1.0 - a - b
            if c < 0.1 or c > 0.8:
                continue
            weights = [a, b, c]
            if fixed_zero:
                for idx in fixed_zero:
                    weights[idx] = 0.0
                total = sum(weights)
                if total <= 0:
                    continue
                weights = [w / total for w in weights]
            candidates.append(tuple(weights))
    for weights in candidates:
        scores = components @ np.asarray(weights, dtype=np.float32)
        try:
            auc = roc_auc_score(y_val, scores)
        except ValueError:
            continue
        fpr95 = fpr_at_95_tpr(y_val, scores)
        key = (auc, -fpr95)
        if best is None or key > best[0]:
            best = (key, weights)
    if best is None:
        raise ValueError("Unable to select weights from validation set.")
    return best[1]


def split_pairs_by_query(records, pairs, seed, val_ratio=0.7):
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split = int(val_ratio * len(indices))
    val_queries = set(indices[:split])
    val_pairs = [p for p in pairs if p[0] in val_queries]
    test_pairs = [p for p in pairs if p[0] not in val_queries]
    if not val_pairs or not test_pairs:
        raise ValueError("Query-disjoint split produced an empty validation or test set.")
    return val_pairs, test_pairs


def evaluate(labels, types, method_scores):
    rows = []
    for method, scores in method_scores.items():
        scores = np.asarray(scores)
        labels_arr = np.asarray(labels)
        row = {
            "method": method,
            "overall_auroc": roc_auc_score(labels_arr, scores),
            "overall_fpr95": fpr_at_95_tpr(labels_arr, scores),
        }
        for typ in ["joint_ood", "semantic_ood"]:
            mask = np.asarray([(t == "id" or t == typ) for t in types])
            y = labels_arr[mask]
            s = scores[mask]
            row[f"{typ}_auroc"] = roc_auc_score(y, s)
            row[f"{typ}_fpr95"] = fpr_at_95_tpr(y, s)
        rows.append(row)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        with alt.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def write_text_replace(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as f:
            f.write(text)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        with alt.open("w", encoding="utf-8") as f:
            f.write(text)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--granularity", choices=["turn", "session", "hybrid"], default="turn")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pairs-per-record", type=int, default=1)
    parser.add_argument("--close-threshold", type=float, default=0.55)
    parser.add_argument("--far-threshold", type=float, default=0.25)
    parser.add_argument("--anchor-k", type=int, default=5)
    parser.add_argument("--hard-top-k", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument(
        "--structure-score", choices=["local_absence", "local_gap", "dispersion", "hybrid"], default="local_absence"
    )
    parser.add_argument(
        "--edge-policy", choices=["typed", "untyped", "temporal_only", "relation_only"], default="typed"
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--write-pair-scores", action="store_true", help="Write test-pair component diagnostics to results.")
    parser.add_argument("--promote", action="store_true", help="Write full-run outputs into results.")
    parser.add_argument("--frontier-k", type=int, default=5)
    parser.add_argument("--novelty-floor", type=float, default=0.15)
    parser.add_argument("--bridge-hops", type=int, default=3)
    parser.add_argument("--external-graph-k", type=int, default=4)
    parser.add_argument("--candidate-per-graph", type=int, default=8)
    parser.add_argument("--bridge-sim", type=float, default=0.75)
    parser.add_argument("--max-repair-nodes", type=int, default=4)
    parser.add_argument("--max-uncovered-tokens", type=int, default=0)
    parser.add_argument("--component-penalty", type=float, default=0.75)
    parser.add_argument("--knn-k", type=int, default=10)
    args = parser.parse_args()
    import longmemeval_repair_cost_probe_run as repair_probe

    start = time.time()
    print("[1/8] Loading LongMemEval-S cleaned dataset", flush=True)
    raw = load_examples(args.limit)
    records = [build_memory_record(ex, granularity=args.granularity) for ex in raw]
    print(f"Loaded records={len(records)}", flush=True)

    print("[2/8] Loading sentence encoder", flush=True)
    model = SentenceTransformer(args.model, local_files_only=True)

    print("[3/8] Encoding queries and memory nodes", flush=True)
    queries = [r["question"] for r in records]
    q_emb = encode_texts(model, queries, args.batch_size)
    all_node_texts = []
    spans = []
    offset = 0
    for r in records:
        texts = [n["text"] for n in r["nodes"]]
        all_node_texts.extend(texts)
        spans.append((offset, offset + len(texts)))
        offset += len(texts)
    node_all = encode_texts(model, all_node_texts, args.batch_size)
    node_embs = [node_all[s:e] for s, e in spans]
    nbr_embs = [graph_neighbor_embeddings(r, e) for r, e in zip(records, node_embs)]
    graph_embs = [mean_pool(e) for e in node_embs]

    print("[4/8] Writing processed metadata", flush=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(RAW_PATH.relative_to(ROOT)),
        "records": len(records),
        "nodes": int(sum(len(r["nodes"]) for r in records)),
        "model": args.model,
        "granularity": args.granularity,
        "structure_score": args.structure_score,
        "edge_policy": args.edge_policy,
        "seed": args.seed,
        "note": "Full real LongMemEval-S cleaned records unless --limit is explicitly set.",
    }
    write_text_replace(PROCESSED_DIR / "metadata.json", json.dumps(meta, indent=2))

    print("[5/8] Constructing real query-graph ID/OOD pairs", flush=True)
    pairs = make_pairs(
        records,
        graph_embs,
        q_emb,
        node_embs,
        args.seed,
        args.pairs_per_record,
        args.close_threshold,
        args.far_threshold,
        args.hard_top_k,
    )
    val_pairs, test_pairs = split_pairs_by_query(records, pairs, args.seed)
    print(f"pairs={len(pairs)} val={len(val_pairs)} test={len(test_pairs)} types={Counter(t for _, _, t in pairs)}", flush=True)

    print("[5.5/8] Computing repair-cost features for all pairs", flush=True)
    token_idf = repair_probe.build_token_idf(records)
    default_idf = float(np.mean(list(token_idf.values()))) if token_idf else 1.0
    repair_probe.node_embs_global = node_embs
    caches = [repair_probe.build_graph_cache(record, emb, args.bridge_hops) for record, emb in zip(records, node_embs)]
    graph_support = query_graph_semantic_support(q_emb, node_embs, args.hard_top_k)
    pair_repair_features = {}
    for idx, pair in enumerate(pairs, 1):
        qi, gi, typ = pair
        query_tokens = repair_probe.tokenize_query(records[qi])
        token_weights = repair_probe.weighted_token_mass(query_tokens, token_idf, default_idf)
        current_cache = caches[gi]
        selected, covered_tokens, semantic = repair_probe.greedy_support_frontier(
            query_tokens, token_weights, q_emb[qi], current_cache, args.frontier_k, args.novelty_floor
        )
        components, component_map = repair_probe.support_components(selected, current_cache, args.bridge_hops)
        candidates = repair_probe.external_candidates(
            qi, gi, query_tokens, token_weights, q_emb[qi], graph_support, node_embs, caches, args
        )
        repair = repair_probe.greedy_repair_cost(
            query_tokens,
            token_weights,
            selected,
            covered_tokens,
            component_map,
            components,
            current_cache,
            candidates,
            args,
        )
        pair_repair_features[pair] = np.asarray(
            [
                float(repair["repair_cost"]),
                float(repair["repair_nodes"]),
                float(repair["residual_uncovered"]),
                float(repair["components_remaining"]),
                float(sum(token_weights[tok] for tok in covered_tokens) / float(max(sum(token_weights.values()), 1e-8))),
            ],
            dtype=np.float32,
        )
        if idx % 100 == 0:
            print(f"  repair featurized {idx}/{len(pairs)}", flush=True)

    print("[6/8] Fitting Mahalanobis baseline and calibrating GARDEN weights", flush=True)
    graph_matrix = np.vstack(graph_embs)
    mean, precision = mahalanobis_fit(graph_matrix)

    def pair_components(pair):
        qi, gi, typ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        sims = nodes @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        return garden_components(
            qe, nodes, nbr, records[gi], anchors, args.cutoff, args.anchor_k, args.temperature, args.structure_score, args.edge_policy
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
        qi, gi, typ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        sims = nodes @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        return retrieval_features(
            records[qi],
            records[gi],
            qe,
            nodes,
            nbr,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )

    print("[6/8] Preparing external acquisition-gain candidates", flush=True)
    external_support = query_graph_semantic_support(q_emb, node_embs, args.hard_top_k)

    def best_external_graph(qi, gi):
        if len(records) <= 1:
            raise ValueError("AcquisitionGain requires at least two memory graphs.")
        scores = external_support[qi].copy()
        scores[gi] = -np.inf
        return int(np.argmax(scores))

    def pair_acquisition_features(pair, memory_feats=None):
        qi, gi, typ = pair
        if memory_feats is None:
            memory_feats = pair_features(pair)
        ext_gi = best_external_graph(qi, gi)
        qe = q_emb[qi]
        ext_nodes = node_embs[ext_gi]
        ext_nbr = nbr_embs[ext_gi]
        ext_sims = ext_nodes @ qe
        ext_anchors = np.argsort(-ext_sims)[: args.anchor_k].tolist()
        external_feats = retrieval_features(
            records[qi],
            records[ext_gi],
            qe,
            ext_nodes,
            ext_nbr,
            ext_anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        acq = acquisition_features(memory_feats, external_feats)
        repair = pair_repair_features[pair]
        return np.concatenate([acq, repair]), ext_gi, external_feats

    val_features = np.vstack([pair_features(p) for p in val_pairs])
    val_acq_features = np.vstack([pair_acquisition_features(p, feats)[0] for p, feats in zip(val_pairs, val_features)])
    garden_val_acq_features = augment_acquisition_boundary_contrast(val_acq_features)
    boundary_contrast_indices = acquisition_boundary_contrast_feature_indices(val_acq_features.shape[1])
    feature_normalizer = fit_feature_normalizer(val_features)
    acq_feature_normalizer = fit_feature_normalizer(val_acq_features)

    from garden_adaptive_core import (
        adaptive_component_selection_exhaustive,
        fit_mc_dropout, mc_dropout_scores, incremental_ood_simulation,
        select_garden_detector_family,
    )

    print("[6.5/8] Adaptive Component Activation (ACA)", flush=True)

    REPAIR_FEATURE_INDICES = [34, 35, 36, 37, 38]
    acq_components = {
        "semantic": SEMANTIC_FEATURE_INDICES,
        "neighbor": NEIGHBOR_FEATURE_INDICES,
        "structure": STRUCTURE_FEATURE_INDICES,
        "temporal": TEMPORAL_FEATURE_INDICES,
        "energy_gain": ACQ_ENERGY_GAIN_INDICES,
        "semantic_gain": ACQ_SEMANTIC_GAIN_INDICES,
        "graph_gain": ACQ_GRAPH_GAIN_INDICES,
        "temporal_gain": ACQ_TEMPORAL_GAIN_INDICES,
        "external_semantic": ACQ_EXTERNAL_SEMANTIC_INDICES,
        "repair": REPAIR_FEATURE_INDICES,
        "boundary_contrast": boundary_contrast_indices,
    }
    evidence_union_heads = {
        "semantic": SEMANTIC_FEATURE_INDICES,
        "boundary": sorted(
            set(NEIGHBOR_FEATURE_INDICES + STRUCTURE_FEATURE_INDICES + TEMPORAL_FEATURE_INDICES)
        ),
        "external": sorted(
            set(
                ACQ_EXTERNAL_SEMANTIC_INDICES
                + ACQ_ENERGY_GAIN_INDICES
                + ACQ_SEMANTIC_GAIN_INDICES
                + ACQ_GRAPH_GAIN_INDICES
                + ACQ_TEMPORAL_GAIN_INDICES
                + REPAIR_FEATURE_INDICES
                + boundary_contrast_indices
            )
        ),
    }
    evidence_margin_specs = {
        "semantic": [(0, 1), (4, -1), (5, -1), (8, -1), (9, -1), (13, -1)],
        "boundary": [(1, 1), (2, 1), (3, 1), (7, -1), (10, 1), (11, 1), (12, -1)],
        "external": (
            [(14, -1), (18, 1), (19, 1), (23, 1), (27, 1)]
            + [(idx, 1) for idx in ACQ_ENERGY_GAIN_INDICES + ACQ_SEMANTIC_GAIN_INDICES + ACQ_GRAPH_GAIN_INDICES + ACQ_TEMPORAL_GAIN_INDICES]
            + [(34, -1), (35, -1), (36, -1), (37, -1), (38, 1)]
            + [(idx, 1) for idx in boundary_contrast_indices]
        ),
    }
    val_types = [p[2] for p in val_pairs]
    aca_names, aca_indices, aca_score, aca_history = adaptive_component_selection_exhaustive(
        garden_val_acq_features, val_labels, [p[2] for p in val_pairs], acq_components, base="auto", criterion="joint_weighted"
    )
    print(f"ACA selected components: {aca_names} (val_score={aca_score:.4f})", flush=True)
    for step_name, step_score in aca_history:
        print(f"  ACA step: +{step_name} -> score={step_score:.4f}", flush=True)
    selection_margin = 0.01
    garden_score_fn, garden_selection, garden_candidate_metrics = select_garden_detector_family(
        garden_val_acq_features,
        val_labels,
        val_types,
        acq_components,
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
        garden_val_acq_features,
        val_labels,
        list(range(len(val_labels))),
        garden_selection["feature_indices"],
        seed=args.seed,
        hidden_dim=32,
        dropout_p=0.2,
        epochs=120,
        lr=0.003,
    )

    lr_trace = fit_lr_detector(val_features, val_labels, TRACE_FEATURE_INDICES)
    lr_semantic = fit_lr_detector(val_features, val_labels, SEMANTIC_FEATURE_INDICES)
    lr_trace_no_structure = fit_lr_detector(val_features, val_labels, TRACE_NO_STRUCTURE_INDICES)
    lr_trace_no_temporal = fit_lr_detector(val_features, val_labels, TRACE_NO_TEMPORAL_INDICES)
    lr_trace_struct_temp_only = fit_lr_detector(val_features, val_labels, TRACE_STRUCT_TEMP_ONLY_INDICES)
    lr_graph_full = fit_lr_detector(val_features, val_labels)
    lr_trace_aka = fit_lr_detector(val_acq_features, val_labels, ACQ_TRACE_AKA_INDICES)
    lr_semantic_ag = fit_lr_detector(val_acq_features, val_labels, ACQ_SEMANTIC_AG_INDICES)
    lr_external_semantic = fit_lr_detector(val_acq_features, val_labels, ACQ_EXTERNAL_SEMANTIC_INDICES)
    lr_ag_only = fit_lr_detector(val_acq_features, val_labels, ACQ_GAIN_INDICES)

    val_id_qindices = sorted({p[0] for p in val_pairs if p[2] == "id"})
    if len(val_id_qindices) >= 2:
        knn_id_model = NearestNeighbors(n_neighbors=max(1, min(args.knn_k, len(val_id_qindices))), metric="cosine")
        knn_id_model.fit(q_emb[val_id_qindices])
    else:
        raise ValueError("KNN-IDQuery baseline requires at least two validation ID queries.")

    print("[7/8] Scoring test pairs", flush=True)
    scoring_start = time.time()
    labels = []
    types = []
    method_scores = {
        "Energy": [],
        "Mahalanobis": [],
        "GNN-MSP": [],
        "GNNSafe-Energy": [],
        "KNN-IDQuery": [],
        "GARDEN": [],
        "GARDEN-raw": [],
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
        "External-MaxSim": [],
        "External-TopKMean": [],
        "Acquisition-Gain": [],
        "External-semantic-LR": [],
        "TRACE-semantic+AG": [],
        "TRACE-AKA": [],
        "TRACE-AKA-gain-only": [],
    }
    pair_score_rows = []
    test_feature_rows = []
    test_acq_feature_rows = []
    test_garden_feature_rows = []
    for idx, pair in enumerate(test_pairs, 1):
        qi, gi, typ = pair
        qe = q_emb[qi]
        nodes = node_embs[gi]
        nbr = nbr_embs[gi]
        anchors = np.argsort(-(nodes @ qe))[: args.anchor_k].tolist()
        labels.append(0 if typ == "id" else 1)
        types.append(typ)
        energy = energy_score(qe, nodes, args.temperature)
        maha = mahalanobis_score(qe, mean, precision)
        msp = gnn_msp_score(qe, nbr)
        gnnsafe = gnnsafe_energy_score(qe, nodes, records[gi], args.temperature, args.edge_policy)
        knn_dist = float(knn_id_model.kneighbors(qe.reshape(1, -1))[0].mean())
        components_raw = garden_components(
            qe, nodes, nbr, records[gi], anchors, args.cutoff, args.anchor_k, args.temperature, args.structure_score, args.edge_policy
        )
        components_norm = normalize_components(components_raw, normalizer)
        garden = float(components_norm @ np.asarray(weights, dtype=np.float32))
        garden_no_struct = float(components_norm @ np.asarray(weights_no_struct, dtype=np.float32))
        garden_no_nbr = float(components_norm @ np.asarray(weights_no_nbr, dtype=np.float32))
        feats = retrieval_features(
            records[qi],
            records[gi],
            qe,
            nodes,
            nbr,
            anchors,
            args.temperature,
            args.structure_score,
            args.cutoff,
            args.anchor_k,
        )
        acq_feats, ext_gi, external_feats = pair_acquisition_features(pair, feats)
        test_feature_rows.append(feats)
        test_acq_feature_rows.append(acq_feats)
        garden_feats = augment_acquisition_boundary_contrast(acq_feats.reshape(1, -1))
        test_garden_feature_rows.append(garden_feats.reshape(-1))
        garden_aca = float(garden_score_fn(garden_feats)[0])
        method_scores["Energy"].append(energy)
        method_scores["Mahalanobis"].append(maha)
        method_scores["GNN-MSP"].append(msp)
        method_scores["GNNSafe-Energy"].append(gnnsafe)
        method_scores["KNN-IDQuery"].append(knn_dist)
        method_scores["GARDEN"].append(garden_aca)
        method_scores["GARDEN-raw"].append(garden)
        method_scores["GARDEN-no-struct"].append(garden_no_struct)
        method_scores["GARDEN-no-nbr"].append(garden_no_nbr)
        method_scores["MaxSim"].append(-float(feats[4]))
        method_scores["TopKMean"].append(-float(feats[5]))
        method_scores["Neighbor-Energy"].append(float(feats[1]))
        method_scores["TRACE-semantic"].append(0.0)
        method_scores["TRACE"].append(0.0)
        method_scores["TRACE-no-structure"].append(0.0)
        method_scores["TRACE-no-temporal"].append(0.0)
        method_scores["TRACE-struct-temp-only"].append(0.0)
        method_scores["Graph-LR-full"].append(0.0)
        method_scores["External-MaxSim"].append(float(external_feats[4]))
        method_scores["External-TopKMean"].append(float(external_feats[5]))
        method_scores["Acquisition-Gain"].append(float(acq_feats[29]))
        method_scores["External-semantic-LR"].append(0.0)
        method_scores["TRACE-semantic+AG"].append(0.0)
        method_scores["TRACE-AKA"].append(0.0)
        method_scores["TRACE-AKA-gain-only"].append(0.0)
        if args.write_pair_scores:
            pair_score_rows.append(
                {
                    "pair_index": idx,
                    "query_record": records[qi]["question_id"],
                    "graph_record": records[gi]["question_id"],
                    "type": typ,
                    "label": 0 if typ == "id" else 1,
                    "energy": energy,
                    "mahalanobis": maha,
                    "gnn_msp": msp,
                    "gnnsafe_energy": gnnsafe,
                    "garden": garden,
                    "garden_no_struct": garden_no_struct,
                    "garden_no_nbr": garden_no_nbr,
                    "e_sem_raw": float(components_raw[0]),
                    "d_struct_raw": float(components_raw[1]),
                    "e_nbr_raw": float(components_raw[2]),
                    "e_sem_norm": float(components_norm[0]),
                    "d_struct_norm": float(components_norm[1]),
                    "e_nbr_norm": float(components_norm[2]),
                    "max_sim": float(feats[4]),
                    "topk_sim_mean": float(feats[5]),
                    "max_token_coverage": float(feats[8]),
                    "topk_token_coverage": float(feats[9]),
                    "min_date_gap_log1p": float(feats[10]),
                    "mean_date_gap_log1p": float(feats[11]),
                    "top_edge_density": float(feats[12]),
                    "top_sim01_mean": float(feats[13]),
                    "external_graph_record": records[ext_gi]["question_id"],
                    "external_max_sim": float(external_feats[4]),
                    "external_topk_sim_mean": float(external_feats[5]),
                    "external_structure_score": float(external_feats[3]),
                    "external_mean_date_gap_log1p": float(external_feats[11]),
                    "acquisition_energy_gain": float(acq_feats[28]),
                    "acquisition_max_sim_gain": float(acq_feats[29]),
                    "acquisition_topk_gain": float(acq_feats[30]),
                    "acquisition_token_gain": float(acq_feats[31]),
                    "acquisition_structure_gain": float(acq_feats[32]),
                    "acquisition_temporal_gain": float(acq_feats[33]),
                }
            )
        if idx % 100 == 0:
            print(f"  scored {idx}/{len(test_pairs)}", flush=True)

    test_features = np.vstack(test_feature_rows)
    test_acq_features = np.vstack(test_acq_feature_rows)
    test_garden_features = np.vstack(test_garden_feature_rows)
    test_mc_mean, test_mc_var, test_mc_entropy = mc_dropout_scores(mc_dropout_model, test_garden_features, samples=30)
    semantic_lr_scores = lr_score(lr_semantic, test_features)
    trace_scores = lr_score(lr_trace, test_features)
    trace_no_structure_scores = lr_score(lr_trace_no_structure, test_features)
    trace_no_temporal_scores = lr_score(lr_trace_no_temporal, test_features)
    trace_struct_temp_only_scores = lr_score(lr_trace_struct_temp_only, test_features)
    graph_full_scores = lr_score(lr_graph_full, test_features)
    trace_aka_scores = lr_score(lr_trace_aka, test_acq_features)
    semantic_ag_scores = lr_score(lr_semantic_ag, test_acq_features)
    external_semantic_scores = lr_score(lr_external_semantic, test_acq_features)
    ag_only_scores = lr_score(lr_ag_only, test_acq_features)
    method_scores["TRACE-semantic"] = semantic_lr_scores.tolist()
    method_scores["TRACE"] = trace_scores.tolist()
    method_scores["TRACE-no-structure"] = trace_no_structure_scores.tolist()
    method_scores["TRACE-no-temporal"] = trace_no_temporal_scores.tolist()
    method_scores["TRACE-struct-temp-only"] = trace_struct_temp_only_scores.tolist()
    method_scores["Graph-LR-full"] = graph_full_scores.tolist()
    method_scores["External-semantic-LR"] = external_semantic_scores.tolist()
    method_scores["TRACE-semantic+AG"] = semantic_ag_scores.tolist()
    method_scores["TRACE-AKA"] = trace_aka_scores.tolist()
    method_scores["TRACE-AKA-gain-only"] = ag_only_scores.tolist()
    if args.write_pair_scores:
        for (
            row,
            sem_score,
            trace_score,
            no_struct,
            no_temp,
            st_only,
            graph_full,
            ext_sem,
            sem_ag,
            trace_aka,
            ag_only,
        ) in zip(
            pair_score_rows,
            semantic_lr_scores,
            trace_scores,
            trace_no_structure_scores,
            trace_no_temporal_scores,
            trace_struct_temp_only_scores,
            graph_full_scores,
            external_semantic_scores,
            semantic_ag_scores,
            trace_aka_scores,
            ag_only_scores,
        ):
            row["trace_semantic"] = float(sem_score)
            row["trace"] = float(trace_score)
            row["trace_no_structure"] = float(no_struct)
            row["trace_no_temporal"] = float(no_temp)
            row["trace_struct_temp_only"] = float(st_only)
            row["graph_lr_full"] = float(graph_full)
            row["external_semantic_lr"] = float(ext_sem)
            row["trace_semantic_ag"] = float(sem_ag)
            row["trace_aka"] = float(trace_aka)
            row["trace_aka_gain_only"] = float(ag_only)

    scoring_elapsed = time.time() - scoring_start
    print(f"[7/8] Scoring completed in {scoring_elapsed:.2f}s ({scoring_elapsed/len(test_pairs):.4f}s per test pair)", flush=True)
    print("[8/8] Evaluating and writing outputs", flush=True)
    rows = evaluate(labels, types, method_scores)
    for row in rows:
        print(row, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DATA.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "longmemeval_ood_detection_results.csv", rows)
    unc_rows = [
        {
            "method": "GARDEN-UQ",
            **evaluate(labels, types, {"GARDEN-UQ": test_mc_mean.tolist()})[0],
            "mean_variance": float(np.mean(test_mc_var)),
            "mean_entropy": float(np.mean(test_mc_entropy)),
            "test_pairs": len(test_pairs),
        }
    ]
    write_csv(OUT_DIR / "longmemeval_ood_detection_uncertainty_results.csv", unc_rows)
    incremental_methods = {
        "GARDEN": method_scores["GARDEN"],
        "TRACE-AKA": method_scores["TRACE-AKA"],
    }
    incremental_val_scores = {
        "GARDEN": garden_score_fn(garden_val_acq_features),
        "TRACE-AKA": lr_score(lr_trace_aka, val_acq_features),
    }
    inc_rows = incremental_ood_simulation(
        incremental_methods, np.asarray(labels), list(range(len(labels))),
        validation_scores=incremental_val_scores,
        validation_labels=val_labels,
        batch_size=max(50, len(labels) // 20), max_window=1000,
    )
    write_csv(OUT_DIR / "longmemeval_ood_detection_incremental_results.csv", inc_rows)
    config = vars(args)
    config["weights"] = list(map(float, weights))
    config["weights_no_struct"] = list(map(float, weights_no_struct))
    config["weights_no_nbr"] = list(map(float, weights_no_nbr))
    config["component_normalizer_mean"] = list(map(float, normalizer[0]))
    config["component_normalizer_std"] = list(map(float, normalizer[1]))
    config["garden_selector"] = garden_selection["key"]
    config["garden_selector_label"] = garden_selection["label"]
    config["garden_selection_margin"] = selection_margin
    config["garden_selected_feature_indices"] = garden_selection["feature_indices"]
    config["garden_candidate_metrics"] = garden_candidate_metrics
    config["lr_feature_names"] = [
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
    ]
    config["semantic_lr_feature_indices"] = SEMANTIC_FEATURE_INDICES
    config["neighbor_lr_feature_indices"] = NEIGHBOR_FEATURE_INDICES
    config["structure_lr_feature_indices"] = STRUCTURE_FEATURE_INDICES
    config["temporal_lr_feature_indices"] = TEMPORAL_FEATURE_INDICES
    config["graph_temp_feature_indices"] = GRAPH_TEMP_FEATURE_INDICES
    config["trace_feature_indices"] = TRACE_FEATURE_INDICES
    config["trace_no_structure_feature_indices"] = TRACE_NO_STRUCTURE_INDICES
    config["trace_no_temporal_feature_indices"] = TRACE_NO_TEMPORAL_INDICES
    config["trace_struct_temp_only_feature_indices"] = TRACE_STRUCT_TEMP_ONLY_INDICES
    config["acquisition_feature_names"] = acquisition_feature_names()
    config["garden_feature_names"] = (
        acquisition_feature_names()
        + [
            "repair_cost",
            "repair_nodes",
            "repair_residual_uncovered",
            "repair_components_remaining",
            "repair_covered_token_mass",
        ]
        + acquisition_boundary_contrast_feature_names()
    )
    config["acquisition_memory_feature_indices"] = ACQ_MEMORY_INDICES
    config["acquisition_external_feature_indices"] = ACQ_EXTERNAL_INDICES
    config["acquisition_gain_feature_indices"] = ACQ_GAIN_INDICES
    config["acquisition_energy_gain_feature_indices"] = ACQ_ENERGY_GAIN_INDICES
    config["acquisition_semantic_gain_feature_indices"] = ACQ_SEMANTIC_GAIN_INDICES
    config["acquisition_graph_gain_feature_indices"] = ACQ_GRAPH_GAIN_INDICES
    config["acquisition_temporal_gain_feature_indices"] = ACQ_TEMPORAL_GAIN_INDICES
    config["acquisition_external_semantic_feature_indices"] = ACQ_EXTERNAL_SEMANTIC_INDICES
    config["trace_aka_feature_indices"] = ACQ_TRACE_AKA_INDICES
    config["trace_semantic_ag_feature_indices"] = ACQ_SEMANTIC_AG_INDICES
    config["garden_boundary_contrast_feature_indices"] = boundary_contrast_indices
    config["garden_evidence_union_semantic_head_indices"] = None
    config["garden_evidence_union_boundary_head_indices"] = None
    config["garden_evidence_union_external_head_indices"] = None
    config["garden_evidence_margin_specs"] = None
    config["method_budget_note"] = (
        "TRACE and TRACE-semantic use the same query-disjoint validation split, encoder, "
        "pair construction, StandardScaler, balanced logistic regression calibrator, and test pairs; "
        "they differ only in whether hierarchical structure and temporal consistency features are exposed. "
        "TRACE-AKA additionally uses the same validation split and calibrator type with an equal-budget "
        "external acquisition candidate selected from the real memory-graph pool excluding the current graph; "
        "gold labels are not used to choose the external candidate."
    )
    config["runtime_sec"] = time.time() - start
    write_text_replace(OUT_DIR / "longmemeval_ood_detection_config.json", json.dumps(config, indent=2))
    result_suffix = (
        f"{args.granularity}_{args.structure_score}_seed{args.seed}_"
        f"close{str(args.close_threshold).replace('.', 'p')}_far{str(args.far_threshold).replace('.', 'p')}"
    )
    if args.edge_policy != "typed":
        result_suffix += f"_{args.edge_policy}"
    write_csv(OUT_DIR / f"longmemeval_ood_detection_results_{result_suffix}.csv", rows)
    write_text_replace(OUT_DIR / f"longmemeval_ood_detection_config_{result_suffix}.json", json.dumps(config, indent=2))
    if args.write_pair_scores:
        write_csv(OUT_DIR / f"longmemeval_ood_detection_pair_scores_{result_suffix}.csv", pair_score_rows)
    if args.promote:
        if args.limit is not None:
            raise ValueError("--promote is only allowed for full-data runs without --limit.")
        write_csv(TEX_DATA / "longmemeval_ood_detection_results.csv", rows)
        write_text_replace(TEX_DATA / "longmemeval_ood_detection_config.json", json.dumps(config, indent=2))
        write_csv(TEX_DATA / f"longmemeval_ood_detection_results_{result_suffix}.csv", rows)
        write_text_replace(TEX_DATA / f"longmemeval_ood_detection_config_{result_suffix}.json", json.dumps(config, indent=2))
        write_csv(TEX_DATA / "longmemeval_ood_detection_incremental_results.csv", inc_rows)
        write_csv(TEX_DATA / "longmemeval_ood_detection_uncertainty_results.csv", unc_rows)
    print(f"done runtime_sec={config['runtime_sec']:.2f}", flush=True)


if __name__ == "__main__":
    main()
