import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from longmemeval_ood_detection_run import (
    ACQ_EXTERNAL_SEMANTIC_INDICES,
    ACQ_ENERGY_GAIN_INDICES,
    ACQ_GAIN_INDICES,
    ACQ_GRAPH_GAIN_INDICES,
    ACQ_SEMANTIC_AG_INDICES,
    ACQ_SEMANTIC_GAIN_INDICES,
    ACQ_TEMPORAL_GAIN_INDICES,
    ACQ_TRACE_AKA_INDICES,
    GRAPH_TEMP_FEATURE_INDICES,
    NEIGHBOR_FEATURE_INDICES,
    SEMANTIC_FEATURE_INDICES,
    STRUCTURE_FEATURE_INDICES,
    TEMPORAL_FEATURE_INDICES,
    TRACE_FEATURE_INDICES,
    TRACE_NO_STRUCTURE_INDICES,
    TRACE_NO_TEMPORAL_INDICES,
    TRACE_STRUCT_TEMP_ONLY_INDICES,
    acquisition_boundary_contrast_feature_indices,
    acquisition_boundary_contrast_feature_names,
    acquisition_feature_names,
    acquisition_features,
    augment_acquisition_boundary_contrast,
    add_keyword_bridge_edges,
    content_tokens,
    days_between,
    encode_texts,
    energy_score,
    fit_component_normalizer,
    fit_feature_normalizer,
    fit_lr_detector,
    gap_z,
    garden_components,
    gnn_msp_score,
    graph_neighbor_embeddings,
    graph_structure_score,
    lr_score,
    mean_pool,
    normalize_components,
    normalize_text,
    retrieval_features,
    write_text_replace,
)
import longmemeval_repair_cost_probe_run as repair_probe


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "multihoprag_github"
QUERY_PATH = RAW_DIR / "MultiHopRAG.json"
CORPUS_PATH = RAW_DIR / "corpus.json"
PROCESSED_DIR = ROOT / "data" / "processed" / "multihoprag"
OUT_DIR = ROOT / "results"
TEX_DATA = ROOT / "results"

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "this",
    "to",
    "was",
    "were",
    "which",
    "with",
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
}


FEATURE_NAMES = [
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

ACQ_AKA_NO_GRAPH_INDICES = [idx for idx in ACQ_TRACE_AKA_INDICES if idx not in set(STRUCTURE_FEATURE_INDICES + [32])]
ACQ_AKA_NO_TEMPORAL_INDICES = [idx for idx in ACQ_TRACE_AKA_INDICES if idx not in set(TEMPORAL_FEATURE_INDICES + [33])]
ACQ_AKA_NO_GRAPH_TEMPORAL_INDICES = ACQ_SEMANTIC_AG_INDICES


def raw_requirements():
    missing = [p for p in [QUERY_PATH, CORPUS_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing MultiHop-RAG raw files. Expected real downloaded data under "
            f"{RAW_DIR}. Missing: " + ", ".join(str(p) for p in missing)
        )


def tokenize(text, keep_stop=False):
    toks = TOKEN_RE.findall(normalize_text(text).lower())
    if keep_stop:
        return [t for t in toks if len(t) > 1]
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]


def parse_time(value):
    if not value:
        return None
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return dt


def compact_text(text, max_chars):
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def read_json_list(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def load_corpus():
    rows = read_json_list(CORPUS_PATH)
    docs = []
    seen_titles = set()
    for idx, row in enumerate(rows):
        title = normalize_text(row.get("title", ""))
        if not title:
            raise ValueError(f"Corpus row {idx} has no title.")
        if title in seen_titles:
            raise ValueError(f"Duplicate MultiHop-RAG corpus title: {title}")
        seen_titles.add(title)
        body = normalize_text(row.get("body", ""))
        source = normalize_text(row.get("source", ""))
        category = normalize_text(row.get("category", ""))
        published_at = parse_time(row.get("published_at"))
        if published_at is None:
            raise ValueError(f"Corpus row {idx} has no published_at timestamp.")
        retrieval_text = normalize_text(f"{title}. {source}. {category}. {body}")
        embedding_text = normalize_text(f"{title}. {source}. {category}. {compact_text(body, 1800)}")
        docs.append(
            {
                "doc_id": f"doc_{idx:04d}",
                "title": title,
                "author": normalize_text(row.get("author", "")),
                "source": source,
                "category": category,
                "url": normalize_text(row.get("url", "")),
                "published_at": published_at,
                "body": body,
                "retrieval_text": retrieval_text,
                "embedding_text": embedding_text,
            }
        )
    if not docs:
        raise ValueError("MultiHop-RAG corpus is empty.")
    return docs


def load_queries(corpus_by_title, query_timestamp):
    rows = read_json_list(QUERY_PATH)
    queries = []
    skipped_null = 0
    missing_evidence = []
    for idx, row in enumerate(rows):
        evidence = row.get("evidence_list") or []
        if not evidence:
            skipped_null += 1
            continue
        evidence_titles = []
        evidence_facts = []
        evidence_sources = []
        evidence_categories = []
        for ev in evidence:
            title = normalize_text(ev.get("title", ""))
            if title not in corpus_by_title:
                missing_evidence.append({"query_index": idx, "title": title})
                continue
            evidence_titles.append(title)
            evidence_facts.append(normalize_text(ev.get("fact", "")))
            evidence_sources.append(normalize_text(ev.get("source", "")))
            evidence_categories.append(normalize_text(ev.get("category", "")))
        if missing_evidence:
            continue
        queries.append(
            {
                "question_id": f"multihoprag_q_{idx}",
                "raw_index": idx,
                "question": normalize_text(row.get("query", "")),
                "answer": normalize_text(row.get("answer", "")),
                "question_type": normalize_text(row.get("question_type", "")),
                "question_timestamp": query_timestamp,
                "evidence_titles": sorted(set(evidence_titles)),
                "evidence_facts": evidence_facts,
                "evidence_sources": sorted(set(evidence_sources)),
                "evidence_categories": sorted(set(evidence_categories)),
            }
        )
    if missing_evidence:
        raise ValueError(f"Evidence titles missing from corpus: {missing_evidence[:5]}")
    if not queries:
        raise ValueError("No evidence-bearing MultiHop-RAG queries loaded.")
    return queries, skipped_null, len(rows)


def split_memory_by_time(docs, memory_fraction):
    if not 0.0 < memory_fraction < 1.0:
        raise ValueError("--memory-fraction must be between 0 and 1.")
    ordered = sorted(docs, key=lambda d: (d["published_at"], d["title"]))
    n_memory = int(math.floor(len(ordered) * memory_fraction))
    n_memory = max(1, min(len(ordered) - 1, n_memory))
    memory_docs = ordered[:n_memory]
    external_docs = ordered[n_memory:]
    return memory_docs, external_docs


def attach_labels(queries, memory_titles):
    labelled = []
    for row in queries:
        gold = set(row["evidence_titles"])
        external_gold = sorted(gold - memory_titles)
        memory_gold = sorted(gold & memory_titles)
        label_type = "id" if not external_gold else "external_ood"
        out = row.copy()
        out["memory_gold_titles"] = memory_gold
        out["external_gold_titles"] = external_gold
        out["label_type"] = label_type
        out["ood_label"] = 0 if label_type == "id" else 1
        labelled.append(out)
    counts = Counter(r["label_type"] for r in labelled)
    if len(counts) != 2:
        raise ValueError(f"MultiHop-RAG split must contain ID and external-OOD queries, got {dict(counts)}")
    return labelled


def build_article_graph(docs, graph_id):
    ordered = sorted(docs, key=lambda d: (d["published_at"], d["title"]))
    nodes = []
    for idx, doc in enumerate(ordered):
        nodes.append(
            {
                "node_id": f"{graph_id}::{doc['doc_id']}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "node_kind": "article",
                "date": doc["published_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": doc["published_at"],
                "text": doc["embedding_text"],
                "retrieval_text": doc["retrieval_text"],
                "source": doc["source"],
                "category": doc["category"],
                "url": doc["url"],
                "position": idx,
                "session_position": idx,
                "turn_position": -1,
            }
        )
    graph = nx.DiGraph()
    for idx, node in enumerate(nodes):
        graph.add_node(idx, **node)
    for idx in range(len(nodes) - 1):
        graph.add_edge(idx, idx + 1, rel="temporal_next")
    by_category = defaultdict(list)
    by_source = defaultdict(list)
    for idx, node in enumerate(nodes):
        by_category[node["category"]].append(idx)
        by_source[node["source"]].append(idx)
    for idxs in by_category.values():
        for a, b in zip(idxs, idxs[1:]):
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, rel="category_next")
    for idxs in by_source.values():
        for a, b in zip(idxs, idxs[1:]):
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, rel="source_next")
    add_deterministic_keyword_bridge_edges(graph, nodes)
    return {
        "question_id": graph_id,
        "scene_id": graph_id,
        "question": "",
        "question_timestamp": max(d["published_at"] for d in ordered) + timedelta(days=1),
        "nodes": nodes,
        "graph": graph,
        "min_timestamp": min(d["published_at"] for d in ordered),
        "max_timestamp": max(d["published_at"] for d in ordered),
    }


def add_deterministic_keyword_bridge_edges(graph, nodes, max_edges_per_node=3):
    token_sets = [content_tokens(n["text"]) for n in nodes]
    inverted = defaultdict(list)
    for idx, toks in enumerate(token_sets):
        for tok in sorted(toks):
            inverted[tok].append(idx)
    candidates = [Counter() for _ in nodes]
    for tok in sorted(inverted):
        idxs = inverted[tok]
        if len(idxs) < 2 or len(idxs) > 30:
            continue
        for i in idxs:
            for j in idxs:
                if i != j:
                    candidates[i][j] += 1
    for i, ctr in enumerate(candidates):
        ranked = sorted(ctr.items(), key=lambda item: (-item[1], item[0]))
        for j, overlap in ranked[:max_edges_per_node]:
            if overlap >= 2 and not graph.has_edge(i, j):
                graph.add_edge(i, j, rel="keyword_bridge", weight=float(overlap))


def title_to_node(record):
    return {node["title"]: idx for idx, node in enumerate(record["nodes"])}


def filter_graph_by_policy(graph, policy):
    if policy == "typed" or policy is None:
        return graph.to_undirected()
    g = nx.Graph()
    g.add_nodes_from(graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        rel = data.get("rel", "")
        is_temporal = rel == "temporal_next"
        is_relation = rel in {"category_next", "source_next", "keyword_bridge"}
        if policy == "untyped":
            g.add_edge(u, v, **data)
        elif policy == "temporal_only" and is_temporal:
            g.add_edge(u, v, **data)
        elif policy == "relation_only" and is_relation:
            g.add_edge(u, v, **data)
    return g


def build_feature_cache(record, cutoff, edge_policy="typed"):
    graph = filter_graph_by_policy(record["graph"], edge_policy)
    return {
        "node_token_sets": [content_tokens(n["text"]) for n in record["nodes"]],
        "graph_undirected": graph,
        "neighborhoods": [
            list(nx.single_source_shortest_path_length(graph, idx, cutoff=cutoff).keys())
            for idx in range(len(record["nodes"]))
        ],
    }


def padded_top_mean_local(values, k):
    if len(values) == 0:
        return 0.0
    vals = np.sort(np.asarray(values, dtype=np.float32))[-k:]
    return float(vals.sum() / float(k))


def graph_support_dispersion_cached(record, sims, anchors):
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


def graph_structure_score_cached(record, cache, sims, anchors, radius, top_k, mode):
    if mode == "dispersion":
        return graph_support_dispersion_cached(record, sims, anchors)
    if len(sims) <= 1:
        return 1.0 if mode == "local_absence" else 0.0
    sim01 = np.clip((np.asarray(sims, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    k = max(1, min(top_k, len(sim01)))
    global_support = padded_top_mean_local(sim01, k)
    best_local = 0.0
    for anchor in dict.fromkeys(anchors):
        if anchor < 0 or anchor >= len(cache["neighborhoods"]):
            continue
        nearby = cache["neighborhoods"][anchor]
        local_support = padded_top_mean_local(sim01[nearby], k)
        best_local = max(best_local, local_support)
    local_gap = float(max(0.0, global_support - best_local))
    local_absence = float(1.0 - best_local)
    if mode == "local_gap":
        return local_gap
    if mode == "local_absence":
        return local_absence
    if mode == "hybrid":
        return 0.5 * graph_support_dispersion_cached(record, sims, anchors) + 0.5 * local_gap
    return graph_structure_score(record, sims, anchors, radius, top_k, mode)


def gnnsafe_energy_score_cached(query_emb, node_emb, cache, temperature, steps=2, alpha=0.85):
    sims = np.asarray(node_emb @ query_emb, dtype=np.float32)
    if len(sims) == 0:
        return 0.0
    graph = cache["graph_undirected"]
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


def retrieval_features_cached(
    query_record,
    graph_record,
    cache,
    query_emb,
    node_emb,
    nbr_emb,
    anchors,
    temperature,
    structure_score,
    cutoff,
    anchor_k,
):
    sims = node_emb @ query_emb
    nbr_sims = nbr_emb @ query_emb
    sim01 = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
    q_tokens = content_tokens(query_record["question"])
    node_token_sets = cache["node_token_sets"]
    if q_tokens:
        token_coverages = [len(q_tokens & toks) / float(len(q_tokens)) for toks in node_token_sets]
    else:
        token_coverages = [0.0 for _ in node_token_sets]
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
    graph = cache["graph_undirected"]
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
            graph_structure_score_cached(graph_record, cache, sims, anchors, cutoff, anchor_k, structure_score),
            float(np.max(sims)),
            float(np.mean(np.sort(sims)[-min(anchor_k, len(sims)) :])),
            float(np.std(np.sort(sims)[-min(anchor_k, len(sims)) :])),
            float(np.max(nbr_sims)),
            float(np.max(token_coverages) if token_coverages else 0.0),
            float(np.mean(sorted(token_coverages, reverse=True)[: min(anchor_k, len(token_coverages))]) if token_coverages else 0.0),
            float(math.log1p(min_date_gap)),
            float(math.log1p(mean_date_gap)),
            float(top_edge_density),
            float(np.mean(sim01[top_nodes]) if top_nodes else 0.0),
        ],
        dtype=np.float32,
    )


def feature_matrix(query_records, query_embs, graph_record, node_emb, nbr_emb, args):
    cache = build_feature_cache(graph_record, args.cutoff, getattr(args, "edge_policy", "typed"))
    rows = []
    for query, qe in zip(query_records, query_embs):
        sims = node_emb @ qe
        anchors = np.argsort(-sims)[: args.anchor_k].tolist()
        rows.append(
            retrieval_features_cached(
                query,
                graph_record,
                cache,
                qe,
                node_emb,
                nbr_emb,
                anchors,
                args.temperature,
                args.structure_score,
                args.cutoff,
                args.anchor_k,
            )
        )
    return np.vstack(rows)


def fit_indexed_lr(features, labels, val_indices, feature_indices):
    train_idx = sorted(val_indices)
    return fit_lr_detector(features[train_idx], labels[train_idx], feature_indices)


def indexed_lr_scores(model, features):
    return lr_score(model, features)


def fit_feature_mahalanobis(features, labels, val_indices, feature_indices):
    train_idx = sorted(i for i in val_indices if int(labels[i]) == 0)
    if len(train_idx) < 2:
        raise ValueError("Mahalanobis baseline needs at least two validation ID examples.")
    x = features[train_idx][:, feature_indices]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    lw = LedoitWolf().fit(x_scaled)
    return scaler, lw.location_, lw.precision_, feature_indices


def feature_mahalanobis_scores(model, features):
    scaler, location, precision, idx = model
    x = scaler.transform(features[:, idx])
    diff = x - location
    return np.einsum("ij,jk,ik->i", diff, precision, diff)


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


def normalized_adjacency(graph):
    undirected = graph.to_undirected()
    n = undirected.number_of_nodes()
    adj = nx.to_numpy_array(undirected, nodelist=list(range(n)), dtype=np.float32)
    adj = adj + np.eye(n, dtype=np.float32)
    adj[adj > 0.0] = 1.0
    degree = adj.sum(axis=1)
    degree[degree <= 0.0] = 1.0
    inv_sqrt = 1.0 / np.sqrt(degree)
    return (adj * inv_sqrt[:, None]) * inv_sqrt[None, :]


class GNNSoftmaxMSP(nn.Module):
    def __init__(self, input_dim, hidden_dim, temperature):
        super().__init__()
        self.node_in = nn.Linear(input_dim, hidden_dim)
        self.node_out = nn.Linear(hidden_dim, hidden_dim)
        self.query_proj = nn.Linear(input_dim, hidden_dim)
        self.temperature = temperature

    def node_repr(self, node_x, adj):
        h = torch.relu(adj @ self.node_in(node_x))
        h = adj @ self.node_out(h)
        return torch.nn.functional.normalize(h, dim=1)

    def forward(self, query_x, node_x, adj):
        nodes = self.node_repr(node_x, adj)
        queries = torch.nn.functional.normalize(self.query_proj(query_x), dim=1)
        return queries @ nodes.T / self.temperature


def fit_gnn_softmax_msp(query_embs, node_emb, graph_record, query_records, val_indices, title_node, args):
    train_rows = []
    positive_masks = []
    n_nodes = len(graph_record["nodes"])
    for idx in sorted(val_indices):
        query = query_records[idx]
        if query["label_type"] != "id":
            continue
        positives = [title_node[t] for t in query["evidence_titles"] if t in title_node]
        if not positives:
            continue
        mask = np.zeros(n_nodes, dtype=bool)
        mask[positives] = True
        train_rows.append(idx)
        positive_masks.append(mask)
    if len(train_rows) < 2:
        raise ValueError("GNN-Softmax-MSP needs at least two validation ID queries with memory evidence.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = GNNSoftmaxMSP(node_emb.shape[1], args.gnn_hidden, args.gnn_temperature).to(device)
    node_x = torch.from_numpy(node_emb.astype(np.float32)).to(device)
    adj = torch.from_numpy(normalized_adjacency(graph_record["graph"])).to(device)
    q_train = torch.from_numpy(query_embs[train_rows].astype(np.float32)).to(device)
    pos_mask = torch.from_numpy(np.vstack(positive_masks)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.gnn_lr, weight_decay=1e-4)
    model.train()
    for epoch in range(args.gnn_epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(q_train, node_x, adj)
        all_lse = torch.logsumexp(logits, dim=1)
        pos_logits = logits.masked_fill(~pos_mask, -1e9)
        pos_lse = torch.logsumexp(pos_logits, dim=1)
        loss = (all_lse - pos_lse).mean()
        loss.backward()
        opt.step()
        if (epoch + 1) % max(args.gnn_epochs // 4, 1) == 0:
            print(f"  gnn-softmax epoch={epoch + 1}/{args.gnn_epochs} loss={float(loss.detach().cpu()):.4f}", flush=True)
    return model, node_x, adj, device, len(train_rows)


def gnn_softmax_scores(model_tuple, query_embs, batch_size):
    model, node_x, adj, device, _ = model_tuple
    model.eval()
    msp_scores = []
    energy_scores = []
    with torch.no_grad():
        for start in range(0, len(query_embs), batch_size):
            q = torch.from_numpy(query_embs[start : start + batch_size].astype(np.float32)).to(device)
            logits = model(q, node_x, adj)
            probs = torch.softmax(logits, dim=1)
            msp_scores.append((1.0 - probs.max(dim=1).values).detach().cpu().numpy())
            energy_scores.append((-torch.logsumexp(logits, dim=1)).detach().cpu().numpy())
    return np.concatenate(msp_scores), np.concatenate(energy_scores)


class BM25Index:
    def __init__(self, nodes, k1=1.5, b=0.75):
        self.nodes = nodes
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(n.get("retrieval_text", n.get("text", ""))) for n in nodes]
        self.lengths = np.asarray([len(toks) for toks in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.lengths.mean()) if len(self.lengths) else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0
        self.term_counts = [Counter(toks) for toks in self.doc_tokens]
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n_docs = max(len(nodes), 1)
        self.idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query_text):
        q_terms = tokenize(query_text)
        scores = np.zeros(len(self.nodes), dtype=np.float32)
        if not q_terms:
            return scores
        q_counter = Counter(q_terms)
        for term in q_counter:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self.term_counts):
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.lengths[idx] / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores


def minmax(values):
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def top_predictions(nodes, scores, top_k):
    order = np.argsort(-np.asarray(scores, dtype=np.float32))[:top_k]
    return [
        {
            "title": nodes[int(i)]["title"],
            "node_index": int(i),
            "score": float(scores[int(i)]),
            "source": nodes[int(i)].get("source", ""),
            "category": nodes[int(i)].get("category", ""),
        }
        for i in order
    ]


def top_indices(scores, k):
    if len(scores) == 0:
        return []
    return np.argsort(-np.asarray(scores, dtype=np.float32))[: min(k, len(scores))].tolist()


def graph_expansion_scores(base_scores, graph, seed_k, depth):
    base_norm = minmax(base_scores)
    n = len(base_norm)
    if n == 0:
        return base_norm
    seeds = np.argsort(-base_scores)[: min(seed_k, n)].tolist()
    undirected = graph.to_undirected()
    expansion = np.zeros(n, dtype=np.float32)
    for seed in seeds:
        lengths = nx.single_source_shortest_path_length(undirected, seed, cutoff=depth)
        for node, dist in lengths.items():
            expansion[node] = max(expansion[node], float(base_norm[seed]) / float(dist + 1))
    degrees = np.asarray([undirected.degree(i) for i in range(n)], dtype=np.float32)
    degree_norm = degrees / max(float(degrees.max()), 1.0)
    return 0.62 * base_norm + 0.33 * expansion + 0.05 * degree_norm


def graph_bridge_boundary_scores(query_text, memory_nodes, memory_base_scores, external_nodes, external_base_scores, external_graph):
    query_terms = set(tokenize(query_text))
    memory_top = np.argsort(-memory_base_scores)[: min(8, len(memory_nodes))].tolist()
    boundary_terms = set()
    boundary_sources = set()
    boundary_categories = set()
    for idx in memory_top:
        node = memory_nodes[idx]
        boundary_terms.update(tokenize(node.get("title", "")))
        boundary_terms.update(tokenize(node.get("text", "")))
        boundary_sources.add(node.get("source", ""))
        boundary_categories.add(node.get("category", ""))
    if query_terms:
        narrowed = boundary_terms & query_terms
        boundary_terms = narrowed if narrowed else query_terms
    external_norm = minmax(external_base_scores)
    seeds = np.argsort(-external_base_scores)[: min(10, len(external_nodes))].tolist()
    undirected = external_graph.to_undirected()
    graph_seed = np.zeros(len(external_nodes), dtype=np.float32)
    seed_set = set(seeds)
    for seed in seeds:
        lengths = nx.single_source_shortest_path_length(undirected, seed, cutoff=2)
        for node, dist in lengths.items():
            graph_seed[node] = max(graph_seed[node], float(external_norm[seed]) / float(dist + 1))
    scores = np.zeros(len(external_nodes), dtype=np.float32)
    for idx, node in enumerate(external_nodes):
        node_terms = set(tokenize(node.get("title", ""))) | set(tokenize(node.get("text", "")))
        text_bridge = len(node_terms & boundary_terms) / float(max(len(boundary_terms), 1))
        source_bridge = 1.0 if node.get("source", "") in boundary_sources else 0.0
        category_bridge = 1.0 if node.get("category", "") in boundary_categories else 0.0
        seed_edges = sum(1 for nbr in undirected.neighbors(idx) if nbr in seed_set) if idx in undirected else 0
        local_seed_density = seed_edges / float(max(len(seed_set), 1))
        lead_prior = 1.0 / math.sqrt(float(idx + 1))
        scores[idx] = float(
            0.50 * external_norm[idx]
            + 0.24 * graph_seed[idx]
            + 0.22 * text_bridge
            + 0.07 * source_bridge
            + 0.08 * category_bridge
            + 0.08 * local_seed_density
            + 0.03 * lead_prior
        )
    return scores


def graph_bridge_rerank_scores(
    query_emb,
    memory_emb,
    memory_base_scores,
    external_emb,
    ext_bm25,
    ext_sem,
    graph_expanded,
    graph_bridge_raw,
    args,
):
    n = len(ext_sem)
    if n == 0:
        return np.asarray([], dtype=np.float32)
    boundary = top_indices(memory_base_scores, args.boundary_k)
    if boundary:
        boundary_sims = external_emb @ memory_emb[boundary].T
        triangle = boundary_sims.mean(axis=1)
    else:
        triangle = external_emb @ query_emb

    candidate_pool = set()
    for score_array in [ext_sem, ext_bm25, graph_expanded, graph_bridge_raw, triangle]:
        candidate_pool.update(top_indices(score_array, args.candidate_pool_k))
    if not candidate_pool:
        candidate_pool = set(range(n))

    score = (
        0.38 * minmax(ext_bm25)
        + 0.22 * minmax(ext_sem)
        + 0.22 * minmax(graph_expanded)
        + 0.10 * minmax(graph_bridge_raw)
        + 0.08 * minmax(triangle)
    )
    masked = np.full(n, -np.inf, dtype=np.float32)
    for idx in candidate_pool:
        masked[idx] = score[idx]
    return masked


def retrieval_tables(query_records, query_embs, memory_record, external_record, memory_emb, external_emb, args):
    memory_bm25 = BM25Index(memory_record["nodes"])
    external_bm25 = BM25Index(external_record["nodes"])
    retrievals = {
        "Memory-BM25": [],
        "External-BM25": [],
        "External-Semantic": [],
        "GraphRAG-Expansion": [],
        "GARDEN-GraphBridge": [],
    }
    for query, qe in zip(query_records, query_embs):
        mem_bm25 = memory_bm25.scores(query["question"])
        ext_bm25 = external_bm25.scores(query["question"])
        mem_sem = memory_emb @ qe
        ext_sem = external_emb @ qe
        mem_base = 0.55 * minmax(mem_bm25) + 0.45 * minmax(mem_sem)
        ext_base = 0.55 * minmax(ext_bm25) + 0.45 * minmax(ext_sem)
        graph_expanded = graph_expansion_scores(ext_base, external_record["graph"], args.graph_seed_k, args.graph_expand_depth)
        graph_bridge_raw = graph_bridge_boundary_scores(
            query["question"],
            memory_record["nodes"],
            mem_base,
            external_record["nodes"],
            ext_base,
            external_record["graph"],
        )
        graph_bridge = graph_bridge_rerank_scores(
            qe,
            memory_emb,
            mem_base,
            external_emb,
            ext_bm25,
            ext_sem,
            graph_expanded,
            graph_bridge_raw,
            args,
        )
        retrievals["Memory-BM25"].append(top_predictions(memory_record["nodes"], mem_bm25, args.evidence_top_k))
        retrievals["External-BM25"].append(top_predictions(external_record["nodes"], ext_bm25, args.evidence_top_k))
        retrievals["External-Semantic"].append(top_predictions(external_record["nodes"], ext_sem, args.evidence_top_k))
        retrievals["GraphRAG-Expansion"].append(top_predictions(external_record["nodes"], graph_expanded, args.evidence_top_k))
        retrievals["GARDEN-GraphBridge"].append(top_predictions(external_record["nodes"], graph_bridge, args.evidence_top_k))
    return retrievals


def split_indices(query_records, seed, val_ratio):
    by_label = defaultdict(list)
    for idx, row in enumerate(query_records):
        by_label[row["label_type"]].append(idx)
    rng = random.Random(seed)
    val = set()
    test = set()
    for indices in by_label.values():
        rng.shuffle(indices)
        split = max(1, min(len(indices) - 1, int(len(indices) * val_ratio)))
        val.update(indices[:split])
        test.update(indices[split:])
    if not val or not test:
        raise ValueError("Split produced empty validation or test set.")
    return val, test


def fpr_at_95_tpr(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return float(np.min(fpr[mask]))


def detection_rows(labels, test_indices, method_scores):
    idx = sorted(test_indices)
    y = labels[idx]
    rows = []
    for method, scores in method_scores.items():
        s = np.asarray(scores, dtype=np.float32)[idx]
        rows.append(
            {
                "method": method,
                "overall_auroc": float(roc_auc_score(y, s)),
                "overall_fpr95": fpr_at_95_tpr(y, s),
                "test_queries": len(idx),
                "test_external_ood": int(y.sum()),
            }
        )
    return rows


def retrieval_rows(query_records, test_indices, retrievals, top_k):
    idx = sorted(test_indices)
    rows = []
    for method, per_query in retrievals.items():
        page_hit = []
        page_set = []
        missing_hit = []
        missing_set = []
        for i in idx:
            query = query_records[i]
            preds = [p["title"] for p in per_query[i][:top_k]]
            pred_set = set(preds)
            gold = set(query["evidence_titles"])
            missing = set(query["external_gold_titles"])
            page_hit.append(bool(gold & pred_set))
            page_set.append(gold <= pred_set)
            if query["label_type"] == "external_ood":
                missing_hit.append(bool(missing & pred_set))
                missing_set.append(missing <= pred_set)
        rows.append(
            {
                "method": method,
                f"all_page_hit_at_{top_k}": float(np.mean(page_hit)),
                f"all_evidence_set_recall_at_{top_k}": float(np.mean(page_set)),
                f"ood_missing_page_hit_at_{top_k}": float(np.mean(missing_hit)),
                f"ood_missing_set_recall_at_{top_k}": float(np.mean(missing_set)),
                "test_queries": len(idx),
                "test_external_ood": len(missing_hit),
            }
        )
    return rows


def prediction_covers_missing(query, predictions, top_k):
    missing = set(query["external_gold_titles"])
    if not missing:
        return False
    pred_set = {p["title"] for p in predictions[:top_k]}
    return missing <= pred_set


def retrieval_case_diagnostics(query_records, test_indices, retrievals, external_record, top_k):
    title_node = title_to_node(external_record)
    graph = external_record["graph"].to_undirected()
    case_rows = []
    numeric_fields = [
        "query_tokens",
        "evidence_count",
        "missing_count",
        "missing_body_chars_mean",
        "missing_degree_mean",
        "missing_degree_max",
    ]
    for i in sorted(test_indices):
        query = query_records[i]
        if query["label_type"] != "external_ood":
            continue
        graphbridge_ok = prediction_covers_missing(query, retrievals["GARDEN-GraphBridge"][i], top_k)
        graphrag_ok = prediction_covers_missing(query, retrievals["GraphRAG-Expansion"][i], top_k)
        if (not graphbridge_ok) and graphrag_ok:
            case_group = "graphbridge_fail_graphrag_success"
        elif (not graphbridge_ok) and (not graphrag_ok):
            case_group = "both_fail"
        elif graphbridge_ok and (not graphrag_ok):
            case_group = "graphbridge_success_graphrag_fail"
        else:
            case_group = "both_success"
        missing_nodes = [external_record["nodes"][title_node[t]] for t in query["external_gold_titles"] if t in title_node]
        missing_degrees = [graph.degree(title_node[n["title"]]) for n in missing_nodes]
        row = {
            "query_id": query["question_id"],
            "case_group": case_group,
            "question_type": query["question_type"],
            "query_tokens": len(tokenize(query["question"])),
            "evidence_count": len(query["evidence_titles"]),
            "missing_count": len(query["external_gold_titles"]),
            "missing_categories": "|".join(sorted({n.get("category", "") for n in missing_nodes})),
            "missing_sources": "|".join(sorted({n.get("source", "") for n in missing_nodes})),
            "missing_body_chars_mean": float(np.mean([len(n.get("retrieval_text", "")) for n in missing_nodes])) if missing_nodes else 0.0,
            "missing_degree_mean": float(np.mean(missing_degrees)) if missing_degrees else 0.0,
            "missing_degree_max": float(np.max(missing_degrees)) if missing_degrees else 0.0,
            "graphbridge_ok": int(graphbridge_ok),
            "graphrag_ok": int(graphrag_ok),
            "external_gold_titles": "|".join(query["external_gold_titles"]),
            "graphbridge_predictions": "|".join(p["title"] for p in retrievals["GARDEN-GraphBridge"][i][:top_k]),
            "graphrag_predictions": "|".join(p["title"] for p in retrievals["GraphRAG-Expansion"][i][:top_k]),
        }
        case_rows.append(row)

    summary_rows = []
    grouped = defaultdict(list)
    for row in case_rows:
        grouped[row["case_group"]].append(row)
    for group, rows in sorted(grouped.items()):
        type_counts = Counter(row["question_type"] for row in rows)
        summary = {
            "case_group": group,
            "count": len(rows),
            "question_type_counts": "|".join(f"{k}:{v}" for k, v in sorted(type_counts.items())),
            "graphbridge_recovered": int(sum(1 for row in rows if row["graphbridge_ok"])),
        }
        for field in numeric_fields:
            summary[f"{field}_mean"] = float(np.mean([float(row[field]) for row in rows])) if rows else 0.0
        summary_rows.append(summary)
    return case_rows, summary_rows


def integrated_feature_for_query(
    query,
    qe,
    acquired_titles,
    memory_docs,
    doc_by_title,
    doc_emb_by_title,
    external_record,
    external_emb,
    external_feats,
    args,
):
    docs = list(memory_docs)
    seen = {d["title"] for d in docs}
    for title in acquired_titles:
        if title not in seen and title in doc_by_title:
            docs.append(doc_by_title[title])
            seen.add(title)
    record = build_article_graph(docs, "multihoprag_integrated")
    node_emb = np.vstack([doc_emb_by_title[node["title"]] for node in record["nodes"]]).astype(np.float32)
    nbr_emb = graph_neighbor_embeddings(record, node_emb)
    memory_feats = feature_matrix([query], np.asarray([qe], dtype=np.float32), record, node_emb, nbr_emb, args)[0]
    acq_feats = acquisition_features(memory_feats, external_feats)
    repair_feats = compute_repair_features(
        [query],
        np.asarray([qe], dtype=np.float32),
        record,
        external_record,
        node_emb,
        external_emb,
        args,
    )[0]
    return np.concatenate([acq_feats, repair_feats])


def integration_rows(query_records, test_indices, retrievals, top_k, before_scores, after_scores, method, retrieval_method):
    idx = sorted(test_indices)
    all_drops = []
    ood_drops = []
    covered_drops = []
    uncovered_drops = []
    resolved = []
    for i in idx:
        query = query_records[i]
        acquired = {p["title"] for p in retrievals[retrieval_method][i][:top_k]}
        missing = set(query["external_gold_titles"])
        covered = bool(missing) and missing <= acquired
        drop = float(before_scores[i] - after_scores[i])
        all_drops.append(drop)
        if query["label_type"] == "external_ood":
            ood_drops.append(drop)
            resolved.append(covered)
            if covered:
                covered_drops.append(drop)
            else:
                uncovered_drops.append(drop)
    return [
        {
            "method": method,
            "all_mean_ood_score_before": float(np.mean([before_scores[i] for i in idx])),
            "all_mean_ood_score_after": float(np.mean([after_scores[i] for i in idx])),
            "all_mean_ood_score_drop": float(np.mean(all_drops)),
            "ood_mean_ood_score_before": float(np.mean([before_scores[i] for i in idx if query_records[i]["label_type"] == "external_ood"])),
            "ood_mean_ood_score_after": float(np.mean([after_scores[i] for i in idx if query_records[i]["label_type"] == "external_ood"])),
            "ood_mean_ood_score_drop": float(np.mean(ood_drops)),
            f"ood_resolved_missing_set_at_{top_k}": float(np.mean(resolved)),
            "covered_ood_mean_score_drop": float(np.mean(covered_drops)) if covered_drops else 0.0,
            "uncovered_ood_mean_score_drop": float(np.mean(uncovered_drops)) if uncovered_drops else 0.0,
            "test_queries": len(idx),
            "test_external_ood": len(ood_drops),
        }
    ]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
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


def build_token_idf_from_records(records):
    df = Counter()
    total = 0
    for record in records:
        for node in record["nodes"]:
            toks = content_tokens(node["text"])
            if not toks:
                continue
            total += 1
            df.update(set(toks))
    if total <= 0:
        return {}
    return {tok: float(np.log(1.0 + total / float(freq))) for tok, freq in df.items()}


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


def compute_repair_features(query_records, q_emb, memory_record, external_record, memory_emb, external_emb, args):
    token_idf = build_token_idf_from_records([memory_record, external_record])
    default_idf = float(np.mean(list(token_idf.values()))) if token_idf else 1.0
    repair_probe.node_embs_global = [memory_emb, external_emb]
    memory_cache = repair_probe.build_graph_cache(memory_record, memory_emb, args.bridge_hops)
    external_cache = repair_probe.build_graph_cache(external_record, external_emb, args.bridge_hops)
    repair_features = []
    for idx, query in enumerate(query_records, 1):
        query_tokens = repair_probe.tokenize_query(query)
        token_weights = repair_probe.weighted_token_mass(query_tokens, token_idf, default_idf)
        selected, covered_tokens, _ = repair_probe.greedy_support_frontier(
            query_tokens,
            token_weights,
            q_emb[idx - 1],
            memory_cache,
            args.frontier_k,
            args.novelty_floor,
        )
        components, component_map = repair_probe.support_components(selected, memory_cache, args.bridge_hops)
        candidates = external_candidates_single(query_tokens, token_weights, q_emb[idx - 1], external_emb, external_cache, args)
        repair = repair_probe.greedy_repair_cost(
            query_tokens,
            token_weights,
            selected,
            covered_tokens,
            component_map,
            components,
            memory_cache,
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


def run(args):
    start = time.time()
    raw_requirements()
    if not args.allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    print("[1/8] Loading MultiHop-RAG corpus and evidence-bearing queries", flush=True)
    corpus_docs = load_corpus()
    corpus_by_title = {d["title"]: d for d in corpus_docs}
    global_query_time = max(d["published_at"] for d in corpus_docs) + timedelta(days=1)
    queries, skipped_null, raw_query_count = load_queries(corpus_by_title, global_query_time)
    if args.limit_queries is not None:
        queries = queries[: args.limit_queries]
    memory_docs, external_docs = split_memory_by_time(corpus_docs, args.memory_fraction)
    memory_titles = {d["title"] for d in memory_docs}
    query_records = attach_labels(queries, memory_titles)
    label_counts = Counter(r["label_type"] for r in query_records)
    type_counts = Counter(r["question_type"] for r in query_records)
    print(
        f"corpus_docs={len(corpus_docs)} memory_docs={len(memory_docs)} external_docs={len(external_docs)} "
        f"queries={len(query_records)} skipped_null={skipped_null} labels={dict(label_counts)}",
        flush=True,
    )

    print("[2/8] Building current-memory and external article graphs", flush=True)
    memory_record = build_article_graph(memory_docs, "multihoprag_memory")
    external_record = build_article_graph(external_docs, "multihoprag_external")
    memory_title_node = title_to_node(memory_record)
    print(
        f"memory_edges={memory_record['graph'].number_of_edges()} external_edges={external_record['graph'].number_of_edges()}",
        flush=True,
    )

    print("[3/8] Loading sentence encoder and encoding queries/articles", flush=True)
    model = SentenceTransformer(args.model, local_files_only=not args.allow_model_download)
    q_emb = encode_texts(model, [q["question"] for q in query_records], args.batch_size)
    all_doc_texts = [d["embedding_text"] for d in corpus_docs]
    all_doc_emb = encode_texts(model, all_doc_texts, args.batch_size)
    doc_emb_by_title = {d["title"]: all_doc_emb[i] for i, d in enumerate(corpus_docs)}
    memory_emb = np.vstack([doc_emb_by_title[n["title"]] for n in memory_record["nodes"]]).astype(np.float32)
    external_emb = np.vstack([doc_emb_by_title[n["title"]] for n in external_record["nodes"]]).astype(np.float32)
    memory_nbr = graph_neighbor_embeddings(memory_record, memory_emb)
    external_nbr = graph_neighbor_embeddings(external_record, external_emb)

    print("[4/8] Writing processed metadata", flush=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "source_queries": str(QUERY_PATH.relative_to(ROOT)),
        "source_corpus": str(CORPUS_PATH.relative_to(ROOT)),
        "raw_queries": raw_query_count,
        "skipped_null_queries_without_evidence": skipped_null,
        "evidence_bearing_queries": len(query_records),
        "corpus_docs": len(corpus_docs),
        "memory_docs": len(memory_docs),
        "external_docs": len(external_docs),
        "memory_fraction": args.memory_fraction,
        "memory_time_min": min(d["published_at"] for d in memory_docs).strftime("%Y-%m-%d"),
        "memory_time_max": max(d["published_at"] for d in memory_docs).strftime("%Y-%m-%d"),
        "external_time_min": min(d["published_at"] for d in external_docs).strftime("%Y-%m-%d"),
        "external_time_max": max(d["published_at"] for d in external_docs).strftime("%Y-%m-%d"),
        "label_counts": dict(label_counts),
        "question_type_counts": dict(type_counts),
        "note": (
            "Real MultiHop-RAG corpus/query files. Current memory is the chronological prefix of "
            "real articles; a query is external-OOD only when at least one gold evidence article "
            "is outside that current memory. Null queries without evidence are excluded."
        ),
    }
    write_text_replace(PROCESSED_DIR / "metadata.json", json.dumps(meta, indent=2))

    print("[5/8] Computing memory/external TRACE-AKA features and retrieval candidates", flush=True)
    memory_features = feature_matrix(query_records, q_emb, memory_record, memory_emb, memory_nbr, args)
    external_features = feature_matrix(query_records, q_emb, external_record, external_emb, external_nbr, args)
    acq_features = np.vstack([acquisition_features(m, e) for m, e in zip(memory_features, external_features)])

    print("[5.5/8] Computing repair-cost features", flush=True)
    repair_features = compute_repair_features(query_records, q_emb, memory_record, external_record, memory_emb, external_emb, args)
    acq_features = np.hstack([acq_features, repair_features])
    garden_acq_features = augment_acquisition_boundary_contrast(acq_features)
    boundary_contrast_indices = acquisition_boundary_contrast_feature_indices(acq_features.shape[1])

    labels = np.asarray([q["ood_label"] for q in query_records], dtype=np.int64)
    val_indices, test_indices = split_indices(query_records, args.seed, args.val_ratio)
    retrievals = retrieval_tables(query_records, q_emb, memory_record, external_record, memory_emb, external_emb, args)
    if args.integration_retrieval_method not in retrievals:
        raise ValueError(
            f"Unknown --integration-retrieval-method {args.integration_retrieval_method}. "
            f"Available: {sorted(retrievals)}"
        )
    print(
        f"validation={len(val_indices)} test={len(test_indices)} "
        f"test_labels={dict(Counter(query_records[i]['label_type'] for i in test_indices))}",
        flush=True,
    )

    print("[6/8] Fitting calibrated OOD baselines and trainable GNN-softmax MSP", flush=True)
    val_labels = labels[sorted(val_indices)]
    component_normalizer = fit_component_normalizer(
        np.vstack(
            [
                garden_components(
                    q_emb[i],
                    memory_emb,
                    memory_nbr,
                    memory_record,
                    np.argsort(-(memory_emb @ q_emb[i]))[: args.anchor_k].tolist(),
                    args.cutoff,
                    args.anchor_k,
                    args.temperature,
                    args.structure_score,
                )
                for i in sorted(val_indices)
            ]
        )
    )
    val_components_norm = normalize_components(
        np.vstack(
            [
                garden_components(
                    q_emb[i],
                    memory_emb,
                    memory_nbr,
                    memory_record,
                    np.argsort(-(memory_emb @ q_emb[i]))[: args.anchor_k].tolist(),
                    args.cutoff,
                    args.anchor_k,
                    args.temperature,
                    args.structure_score,
                )
                for i in sorted(val_indices)
            ]
        ),
        component_normalizer,
    )
    garden_weights = np.asarray([0.34, 0.33, 0.33], dtype=np.float32)
    if len(set(val_labels.tolist())) == 2:
        from longmemeval_ood_detection_run import choose_weights

        garden_weights = np.asarray(choose_weights(val_labels, val_components_norm), dtype=np.float32)
    feature_normalizer = fit_feature_normalizer(memory_features[sorted(val_indices)])
    acq_feature_normalizer = fit_feature_normalizer(acq_features[sorted(val_indices)])
    lr_semantic = fit_indexed_lr(memory_features, labels, val_indices, SEMANTIC_FEATURE_INDICES)
    lr_trace = fit_indexed_lr(memory_features, labels, val_indices, TRACE_FEATURE_INDICES)
    lr_trace_no_structure = fit_indexed_lr(memory_features, labels, val_indices, TRACE_NO_STRUCTURE_INDICES)
    lr_trace_no_temporal = fit_indexed_lr(memory_features, labels, val_indices, TRACE_NO_TEMPORAL_INDICES)
    lr_trace_struct_temp = fit_indexed_lr(memory_features, labels, val_indices, TRACE_STRUCT_TEMP_ONLY_INDICES)
    lr_graph_full = fit_indexed_lr(memory_features, labels, val_indices, list(range(memory_features.shape[1])))
    lr_external_semantic = fit_indexed_lr(acq_features, labels, val_indices, ACQ_EXTERNAL_SEMANTIC_INDICES)
    lr_semantic_ag = fit_indexed_lr(acq_features, labels, val_indices, ACQ_SEMANTIC_AG_INDICES)
    lr_trace_aka = fit_indexed_lr(acq_features, labels, val_indices, ACQ_TRACE_AKA_INDICES)
    lr_trace_aka_no_graph = fit_indexed_lr(acq_features, labels, val_indices, ACQ_AKA_NO_GRAPH_INDICES)
    lr_trace_aka_no_temporal = fit_indexed_lr(acq_features, labels, val_indices, ACQ_AKA_NO_TEMPORAL_INDICES)
    lr_trace_aka_no_graph_temporal = fit_indexed_lr(acq_features, labels, val_indices, ACQ_AKA_NO_GRAPH_TEMPORAL_INDICES)
    lr_gain_only = fit_indexed_lr(acq_features, labels, val_indices, ACQ_GAIN_INDICES)
    maha_memory = fit_feature_mahalanobis(memory_features, labels, val_indices, TRACE_FEATURE_INDICES)
    maha_acq = fit_feature_mahalanobis(acq_features, labels, val_indices, ACQ_TRACE_AKA_INDICES)
    knn_query = fit_knn_query_baseline(q_emb, labels, val_indices, args.knn_k)
    gnn_msp_model = fit_gnn_softmax_msp(q_emb, memory_emb, memory_record, query_records, val_indices, memory_title_node, args)
    gnn_softmax_msp, gnn_softmax_energy = gnn_softmax_scores(gnn_msp_model, q_emb, args.batch_size)

    from garden_adaptive_core import (
        adaptive_component_selection_exhaustive,
        fit_mc_dropout,
        mc_dropout_scores,
        incremental_ood_simulation,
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
    val_sorted = sorted(val_indices)
    val_types = [query_records[i]["label_type"] for i in val_sorted]
    aca_names, aca_indices, aca_score, aca_history = adaptive_component_selection_exhaustive(
        garden_acq_features[val_sorted],
        labels[val_sorted],
        val_types,
        acq_components,
        base="auto",
        criterion="joint_weighted",
    )
    print(f"ACA selected components: {aca_names} (val_score={aca_score:.4f})", flush=True)
    selection_margin = 0.01
    garden_score_fn, garden_selection, garden_candidate_metrics = select_garden_detector_family(
        garden_acq_features[val_sorted],
        labels[val_sorted],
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
    garden_aca_scores = garden_score_fn(garden_acq_features)
    print("[6.6/8] Training GARDEN-UQ uncertainty estimator", flush=True)
    mc_dropout_model = fit_mc_dropout(
        garden_acq_features,
        labels,
        val_indices,
        garden_selection["feature_indices"],
        seed=args.seed,
        hidden_dim=32,
        dropout_p=0.2,
        epochs=120,
        lr=0.003,
    )
    all_mc_mean, all_mc_var, all_mc_entropy = mc_dropout_scores(mc_dropout_model, garden_acq_features, samples=30)

    print("[7/8] Scoring detectors and integration after GraphBridge acquisition", flush=True)
    scoring_start = time.time()
    memory_components = np.vstack(
        [
            garden_components(
                q_emb[i],
                memory_emb,
                memory_nbr,
                memory_record,
                np.argsort(-(memory_emb @ q_emb[i]))[: args.anchor_k].tolist(),
                args.cutoff,
                args.anchor_k,
                args.temperature,
                args.structure_score,
            )
            for i in range(len(query_records))
        ]
    )
    memory_components_norm = normalize_components(memory_components, component_normalizer)
    garden_scores = memory_components_norm @ garden_weights
    memory_cache = build_feature_cache(memory_record, args.cutoff, args.edge_policy)
    gnnsafe_scores = np.asarray(
        [
            gnnsafe_energy_score_cached(q_emb[i], memory_emb, memory_cache, args.temperature)
            for i in range(len(query_records))
        ],
        dtype=np.float32,
    )
    method_scores = {
        "Current-Memory-Energy": memory_features[:, 0],
        "Current-Memory-MaxSim": -memory_features[:, 4],
        "Current-Memory-TopKMean": -memory_features[:, 5],
        "Neighbor-Energy": memory_features[:, 1],
        "GNN-MSP": np.asarray([gnn_msp_score(qe, memory_nbr) for qe in q_emb], dtype=np.float32),
        "GNN-Softmax-MSP": gnn_softmax_msp,
        "GNN-Softmax-Energy": gnn_softmax_energy,
        "GNNSafe-Energy": gnnsafe_scores,
        "KNN-IDQuery": knn_query_scores(knn_query, q_emb),
        "Mahalanobis-TRACE": feature_mahalanobis_scores(maha_memory, memory_features),
        "Mahalanobis-TRACE-AKA": feature_mahalanobis_scores(maha_acq, acq_features),
        "GARDEN": garden_aca_scores,
        "GARDEN-raw": garden_scores,
        "External-MaxSim": external_features[:, 4],
        "External-TopKMean": external_features[:, 5],
        "Acquisition-Gain": acq_features[:, 29],
        "External-semantic-LR": indexed_lr_scores(lr_external_semantic, acq_features),
        "TRACE-semantic": indexed_lr_scores(lr_semantic, memory_features),
        "TRACE": indexed_lr_scores(lr_trace, memory_features),
        "TRACE-no-structure": indexed_lr_scores(lr_trace_no_structure, memory_features),
        "TRACE-no-temporal": indexed_lr_scores(lr_trace_no_temporal, memory_features),
        "TRACE-struct-temp-only": indexed_lr_scores(lr_trace_struct_temp, memory_features),
        "Graph-LR-full": indexed_lr_scores(lr_graph_full, memory_features),
        "TRACE-semantic+AG": indexed_lr_scores(lr_semantic_ag, acq_features),
        "TRACE-AKA": indexed_lr_scores(lr_trace_aka, acq_features),
        "TRACE-AKA-no-graph": indexed_lr_scores(lr_trace_aka_no_graph, acq_features),
        "TRACE-AKA-no-temporal": indexed_lr_scores(lr_trace_aka_no_temporal, acq_features),
        "TRACE-AKA-no-graph-temporal": indexed_lr_scores(lr_trace_aka_no_graph_temporal, acq_features),
        "TRACE-AKA-gain-only": indexed_lr_scores(lr_gain_only, acq_features),
    }
    before_garden = np.asarray(method_scores["GARDEN"], dtype=np.float32)
    coupled_after_garden = before_garden.copy()
    doc_by_title = {d["title"]: d for d in corpus_docs}
    if args.integration_policy in {"coupled", "both"}:
        for pos, i in enumerate(sorted(test_indices), 1):
            acquired_titles = [p["title"] for p in retrievals[args.integration_retrieval_method][i][: args.evidence_top_k]]
            integrated_features = integrated_feature_for_query(
                query_records[i],
                q_emb[i],
                acquired_titles,
                memory_docs,
                doc_by_title,
                doc_emb_by_title,
                external_record,
                external_emb,
                external_features[i],
                args,
            )
            integrated_garden_features = augment_acquisition_boundary_contrast(integrated_features.reshape(1, -1))
            coupled_after_garden[i] = garden_score_fn(integrated_garden_features)[0]
            if pos % 250 == 0:
                print(f"  integrated {pos}/{len(test_indices)} test queries", flush=True)

    scoring_elapsed = time.time() - scoring_start
    print(f"[7/8] Scoring completed in {scoring_elapsed:.2f}s ({scoring_elapsed/len(test_indices):.4f}s per test query)", flush=True)
    det_rows = detection_rows(labels, test_indices, method_scores)
    ret_rows = retrieval_rows(query_records, test_indices, retrievals, args.evidence_top_k)
    case_rows = []
    case_summary_rows = []
    if args.write_retrieval_cases:
        case_rows, case_summary_rows = retrieval_case_diagnostics(query_records, test_indices, retrievals, external_record, args.evidence_top_k)
    int_rows = []
    if args.integration_policy in {"coupled", "both"}:
        int_rows.extend(
            integration_rows(
                query_records,
                test_indices,
                retrievals,
                args.evidence_top_k,
                before_garden,
                coupled_after_garden,
                f"{args.integration_retrieval_method}-integration-coupled",
                args.integration_retrieval_method,
            )
        )
    if args.integration_policy in {"decoupled", "both"}:
        int_rows.extend(
            integration_rows(
                query_records,
                test_indices,
                retrievals,
                args.evidence_top_k,
                before_garden,
                before_garden,
                f"{args.integration_retrieval_method}-integration-decoupled",
                args.integration_retrieval_method,
            )
        )
    for row in det_rows:
        print(row, flush=True)
    for row in ret_rows:
        print(row, flush=True)
    for row in case_summary_rows:
        print(row, flush=True)
    for row in int_rows:
        print(row, flush=True)

    print("[8/8] Writing results results and config", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    edge_tag = getattr(args, "edge_policy", "typed")
    suffix = (
        f"multihoprag_seed{args.seed}_mem{str(args.memory_fraction).replace('.', 'p')}_"
        f"top{args.evidence_top_k}_{args.integration_policy}_"
        f"{'full' if args.limit_queries is None else 'limit' + str(args.limit_queries)}_"
        f"edge{edge_tag}"
    )
    write_csv(OUT_DIR / f"{suffix}_detection_results.csv", det_rows)
    write_csv(OUT_DIR / f"{suffix}_retrieval_results.csv", ret_rows)
    write_csv(OUT_DIR / f"{suffix}_integration_results.csv", int_rows)
    write_csv(OUT_DIR / "multihoprag_ood_acquisition_detection_results.csv", det_rows)
    write_csv(OUT_DIR / "multihoprag_ood_acquisition_retrieval_results.csv", ret_rows)
    write_csv(OUT_DIR / "multihoprag_ood_acquisition_integration_results.csv", int_rows)
    write_csv(OUT_DIR / f"multihoprag_ood_acquisition_{args.integration_policy}_integration_results.csv", int_rows)
    if args.write_retrieval_cases:
        write_csv(OUT_DIR / f"{suffix}_retrieval_case_diagnostics.csv", case_rows)
        write_csv(OUT_DIR / f"{suffix}_retrieval_case_summary.csv", case_summary_rows)
        write_csv(OUT_DIR / "multihoprag_ood_acquisition_retrieval_case_diagnostics.csv", case_rows)
        write_csv(OUT_DIR / "multihoprag_ood_acquisition_retrieval_case_summary.csv", case_summary_rows)
    if args.write_pair_scores:
        score_rows = []
        for i in sorted(test_indices):
            row = {
                "query_id": query_records[i]["question_id"],
                "question_type": query_records[i]["question_type"],
                "label_type": query_records[i]["label_type"],
                "ood_label": int(labels[i]),
                "evidence_titles": "|".join(query_records[i]["evidence_titles"]),
                "external_gold_titles": "|".join(query_records[i]["external_gold_titles"]),
            }
            row.update({name: float(value) for name, value in zip(FEATURE_NAMES, memory_features[i])})
            for method, scores in method_scores.items():
                row[method] = float(np.asarray(scores)[i])
            score_rows.append(row)
        write_csv(OUT_DIR / f"{suffix}_query_scores.csv", score_rows)
    unc_rows = [
        {
            "method": "GARDEN-UQ",
            **detection_rows(labels, test_indices, {"GARDEN-UQ": all_mc_mean})[0],
            "mean_variance": float(np.mean(all_mc_var[sorted(test_indices)])),
            "mean_entropy": float(np.mean(all_mc_entropy[sorted(test_indices)])),
            "test_queries": len(test_indices),
        }
    ]
    write_csv(OUT_DIR / f"{suffix}_uncertainty_results.csv", unc_rows)
    write_csv(OUT_DIR / "multihoprag_ood_acquisition_uncertainty_results.csv", unc_rows)
    incremental_methods = {
        "GARDEN": method_scores["GARDEN"],
        "TRACE-AKA": method_scores["TRACE-AKA"],
    }
    incremental_val_scores = {
        name: np.asarray(scores, dtype=np.float32)[val_sorted]
        for name, scores in incremental_methods.items()
    }
    inc_rows = incremental_ood_simulation(
        incremental_methods, labels, test_indices,
        validation_scores=incremental_val_scores,
        validation_labels=labels[val_sorted],
        batch_size=max(50, len(test_indices) // 20), max_window=1000,
    )
    write_csv(OUT_DIR / f"{suffix}_incremental_results.csv", inc_rows)
    write_csv(OUT_DIR / "multihoprag_ood_acquisition_incremental_results.csv", inc_rows)

    config = vars(args).copy()
    config.update(
        {
            "raw_queries": raw_query_count,
            "skipped_null_queries_without_evidence": skipped_null,
            "queries": len(query_records),
            "corpus_docs": len(corpus_docs),
            "memory_docs": len(memory_docs),
            "external_docs": len(external_docs),
            "memory_time_min": min(d["published_at"] for d in memory_docs).strftime("%Y-%m-%d"),
            "memory_time_max": max(d["published_at"] for d in memory_docs).strftime("%Y-%m-%d"),
            "external_time_min": min(d["published_at"] for d in external_docs).strftime("%Y-%m-%d"),
            "external_time_max": max(d["published_at"] for d in external_docs).strftime("%Y-%m-%d"),
            "label_counts": dict(label_counts),
            "question_type_counts": dict(type_counts),
            "validation_queries": len(val_indices),
            "test_queries": len(test_indices),
            "test_label_counts": dict(Counter(query_records[i]["label_type"] for i in test_indices)),
            "feature_names": FEATURE_NAMES,
            "acquisition_feature_names": acquisition_feature_names(),
            "garden_feature_names": (
                acquisition_feature_names()
                + [
                    "repair_cost",
                    "repair_nodes",
                    "repair_residual_uncovered",
                    "repair_components_remaining",
                    "repair_covered_token_mass",
                ]
                + acquisition_boundary_contrast_feature_names()
            ),
            "semantic_feature_indices": SEMANTIC_FEATURE_INDICES,
            "neighbor_feature_indices": NEIGHBOR_FEATURE_INDICES,
            "structure_feature_indices": STRUCTURE_FEATURE_INDICES,
            "temporal_feature_indices": TEMPORAL_FEATURE_INDICES,
            "graph_temp_feature_indices": GRAPH_TEMP_FEATURE_INDICES,
            "trace_feature_indices": TRACE_FEATURE_INDICES,
            "trace_no_structure_feature_indices": TRACE_NO_STRUCTURE_INDICES,
            "trace_no_temporal_feature_indices": TRACE_NO_TEMPORAL_INDICES,
            "trace_struct_temp_only_feature_indices": TRACE_STRUCT_TEMP_ONLY_INDICES,
            "trace_aka_feature_indices": ACQ_TRACE_AKA_INDICES,
            "trace_aka_no_graph_feature_indices": ACQ_AKA_NO_GRAPH_INDICES,
            "trace_aka_no_temporal_feature_indices": ACQ_AKA_NO_TEMPORAL_INDICES,
            "trace_aka_no_graph_temporal_feature_indices": ACQ_AKA_NO_GRAPH_TEMPORAL_INDICES,
            "acquisition_gain_feature_indices": ACQ_GAIN_INDICES,
            "acquisition_energy_gain_feature_indices": ACQ_ENERGY_GAIN_INDICES,
            "acquisition_semantic_gain_feature_indices": ACQ_SEMANTIC_GAIN_INDICES,
            "acquisition_graph_gain_feature_indices": ACQ_GRAPH_GAIN_INDICES,
            "acquisition_temporal_gain_feature_indices": ACQ_TEMPORAL_GAIN_INDICES,
            "acquisition_external_semantic_feature_indices": ACQ_EXTERNAL_SEMANTIC_INDICES,
            "trace_semantic_ag_feature_indices": ACQ_SEMANTIC_AG_INDICES,
            "garden_boundary_contrast_feature_indices": boundary_contrast_indices,
            "garden_evidence_union_semantic_head_indices": None,
            "garden_evidence_union_boundary_head_indices": None,
            "garden_evidence_union_external_head_indices": None,
            "garden_evidence_margin_specs": None,
            "garden_weights": [float(x) for x in garden_weights],
            "garden_selector": garden_selection["key"],
            "garden_selector_label": garden_selection["label"],
            "garden_selection_margin": selection_margin,
            "garden_selected_feature_indices": garden_selection["feature_indices"],
            "garden_candidate_metrics": garden_candidate_metrics,
            "gnn_softmax_training_id_queries": int(gnn_msp_model[-1]),
            "method_budget_note": (
                "All MultiHop-RAG detectors use the same real query split, chronological current-memory graph, "
                "external article graph, sentence-transformer encoder, validation split, StandardScaler, and "
                "balanced logistic-regression calibrator where applicable. The trainable GNN-Softmax-MSP baseline "
                "trains only on validation ID queries with gold memory evidence nodes and then uses maximum softmax "
                "probability over current-memory graph nodes as its OOD confidence. Retrieval baselines share the "
                "same top-k evidence budget. GraphRAG-Expansion uses external graph neighborhood expansion from "
                "query-retrieved seed articles; GARDEN-GraphBridge additionally uses current-memory boundary "
                "anchors and external graph coherence. Coupled integration inserts only retrieved GraphBridge "
                "articles into current memory and recomputes GARDEN. Decoupled integration treats insertion as a "
                "post-detection memory update and keeps the GARDEN score from the original current-memory graph. Gold "
                "evidence is used only for labels and audit metrics."
            ),
            "runtime_sec": time.time() - start,
        }
    )
    write_text_replace(OUT_DIR / f"{suffix}_config.json", json.dumps(config, indent=2))
    write_text_replace(OUT_DIR / "multihoprag_ood_acquisition_config.json", json.dumps(config, indent=2))
    if args.promote:
        if args.limit_queries is not None:
            raise ValueError("--promote is only allowed for full MultiHop-RAG runs without --limit-queries.")
        write_csv(TEX_DATA / "multihoprag_ood_acquisition_detection_results.csv", det_rows)
        write_csv(TEX_DATA / "multihoprag_ood_acquisition_retrieval_results.csv", ret_rows)
        write_csv(TEX_DATA / "multihoprag_ood_acquisition_integration_results.csv", int_rows)
        write_csv(TEX_DATA / "multihoprag_ood_acquisition_uncertainty_results.csv", unc_rows)
        write_csv(TEX_DATA / "multihoprag_ood_acquisition_incremental_results.csv", inc_rows)
        write_text_replace(TEX_DATA / "multihoprag_ood_acquisition_config.json", json.dumps(config, indent=2))
    print(f"done runtime_sec={config['runtime_sec']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--anchor-k", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument(
        "--structure-score", choices=["local_absence", "local_gap", "dispersion", "hybrid"], default="local_absence"
    )
    parser.add_argument(
        "--edge-policy", choices=["typed", "untyped", "temporal_only", "relation_only"], default="typed"
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--val-ratio", type=float, default=0.7)
    parser.add_argument("--evidence-top-k", type=int, default=5)
    parser.add_argument("--graph-seed-k", type=int, default=12)
    parser.add_argument("--graph-expand-depth", type=int, default=2)
    parser.add_argument("--candidate-pool-k", type=int, default=50)
    parser.add_argument("--boundary-k", type=int, default=5)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--gnn-hidden", type=int, default=128)
    parser.add_argument("--gnn-temperature", type=float, default=0.07)
    parser.add_argument("--gnn-epochs", type=int, default=120)
    parser.add_argument("--gnn-lr", type=float, default=0.002)
    parser.add_argument("--integration-policy", choices=["coupled", "decoupled", "both"], default="decoupled")
    parser.add_argument("--integration-retrieval-method", default="GARDEN-GraphBridge")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--write-retrieval-cases", action="store_true")
    parser.add_argument("--write-pair-scores", action="store_true")
    parser.add_argument("--frontier-k", type=int, default=5)
    parser.add_argument("--novelty-floor", type=float, default=0.15)
    parser.add_argument("--bridge-hops", type=int, default=3)
    parser.add_argument("--candidate-per-graph", type=int, default=10)
    parser.add_argument("--bridge-sim", type=float, default=0.75)
    parser.add_argument("--max-repair-nodes", type=int, default=4)
    parser.add_argument("--max-uncovered-tokens", type=int, default=0)
    parser.add_argument("--component-penalty", type=float, default=0.75)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
