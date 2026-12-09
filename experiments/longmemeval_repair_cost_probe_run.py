import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from longmemeval_ood_detection_run import (
    OUT_DIR,
    PROCESSED_DIR,
    RAW_PATH,
    ROOT,
    build_memory_record,
    content_tokens,
    encode_texts,
    energy_score,
    load_examples,
    make_pairs,
    mean_pool,
    split_pairs_by_query,
)


def safe_sim01(value, eps=1e-4):
    sim01 = (float(value) + 1.0) / 2.0
    return min(max(sim01, eps), 1.0)


def fpr_at_95_tpr(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return float(np.min(fpr[mask]))


def evaluate(labels, types, method_scores):
    rows = []
    labels_arr = np.asarray(labels, dtype=np.int64)
    for method, scores in method_scores.items():
        score_arr = np.asarray(scores, dtype=np.float32)
        row = {
            "method": method,
            "overall_auroc": float(roc_auc_score(labels_arr, score_arr)),
            "overall_fpr95": fpr_at_95_tpr(labels_arr, score_arr),
        }
        for typ in ["joint_ood", "semantic_ood"]:
            mask = np.asarray([(t == "id" or t == typ) for t in types])
            row[f"{typ}_auroc"] = float(roc_auc_score(labels_arr[mask], score_arr[mask]))
            row[f"{typ}_fpr95"] = fpr_at_95_tpr(labels_arr[mask], score_arr[mask])
        rows.append(row)
    return rows


def fit_lr(train_features, train_labels):
    scaler = StandardScaler()
    x = scaler.fit_transform(train_features)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
    clf.fit(x, train_labels)
    return scaler, clf


def lr_scores(model, features):
    scaler, clf = model
    return clf.predict_proba(scaler.transform(features))[:, 1]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def tokenize_query(record):
    tokens = content_tokens(record["question"])
    if tokens:
        return sorted(tokens)
    fallback = [tok for tok in record["question"].lower().split() if len(tok) >= 4]
    return sorted(set(fallback[:8]))


def build_token_idf(records):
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
    return {tok: math.log(1.0 + total / float(freq)) for tok, freq in df.items()}


def weighted_token_mass(tokens, idf_map, default_idf):
    return {tok: float(idf_map.get(tok, default_idf)) for tok in tokens}


def build_graph_cache(record, node_emb, bridge_hops):
    graph = record["graph"].to_undirected()
    token_sets = [content_tokens(node["text"]) for node in record["nodes"]]
    pair_paths = dict(nx.all_pairs_shortest_path_length(graph, cutoff=bridge_hops))
    return {"graph": graph, "token_sets": token_sets, "pair_paths": pair_paths, "node_emb": node_emb}


def node_semantic_support(query_emb, node_emb):
    return np.asarray([safe_sim01(score) for score in node_emb @ query_emb], dtype=np.float32)


def greedy_support_frontier(query_tokens, token_weights, query_emb, cache, frontier_k, novelty_floor):
    token_sets = cache["token_sets"]
    node_emb = cache["node_emb"]
    semantic = node_semantic_support(query_emb, node_emb)
    uncovered = set(query_tokens)
    total_weight = sum(token_weights.values()) if token_weights else 1.0
    selected = []
    covered_tokens = set()
    for _ in range(min(frontier_k, len(token_sets))):
        best = None
        for idx, toks in enumerate(token_sets):
            if idx in selected:
                continue
            token_gain = sum(token_weights[tok] for tok in uncovered & toks) / float(max(total_weight, 1e-8))
            max_prev_sim = max((safe_sim01(node_emb[idx] @ node_emb[prev]) for prev in selected), default=0.0)
            novelty = max(novelty_floor, 1.0 - max_prev_sim)
            utility = 0.50 * token_gain + 0.35 * float(semantic[idx]) + 0.15 * novelty
            if best is None or utility > best[0]:
                best = (utility, idx, token_gain, novelty)
        if best is None or best[0] <= 0.0:
            break
        _, idx, _, _ = best
        selected.append(idx)
        covered_tokens.update(token_sets[idx] & set(query_tokens))
        uncovered = set(query_tokens) - covered_tokens
        if not uncovered:
            break
    return selected, covered_tokens, semantic


def support_components(selected, cache, bridge_hops):
    if not selected:
        return [], {}
    graph = cache["graph"]
    pair_paths = cache["pair_paths"]
    aux = nx.Graph()
    aux.add_nodes_from(selected)
    for i, src in enumerate(selected):
        path_map = pair_paths.get(src, {})
        for dst in selected[i + 1 :]:
            if path_map.get(dst, bridge_hops + 1) <= bridge_hops:
                aux.add_edge(src, dst)
    components = [sorted(comp) for comp in nx.connected_components(aux)]
    comp_map = {}
    for comp_id, comp in enumerate(components):
        for node in comp:
            comp_map[node] = comp_id
    return components, comp_map


def query_graph_support(query_embs, node_embs, top_k):
    support = np.zeros((len(query_embs), len(node_embs)), dtype=np.float32)
    for qi, qe in enumerate(query_embs):
        for gi, nodes in enumerate(node_embs):
            sims = nodes @ qe
            k = min(top_k, len(sims))
            support[qi, gi] = float(np.mean(np.sort(sims)[-k:]))
    return support


def external_candidates(qi, gi, query_tokens, token_weights, query_emb, graph_support, node_embs, caches, args):
    ranked_graphs = np.argsort(-graph_support[qi]).tolist()
    candidates = []
    selected_graphs = 0
    total_weight = sum(token_weights.values()) if token_weights else 1.0
    for ext_gi in ranked_graphs:
        if ext_gi == gi:
            continue
        selected_graphs += 1
        cache = caches[ext_gi]
        semantic = node_semantic_support(query_emb, node_embs[ext_gi])
        order = np.argsort(-semantic)[: min(args.candidate_per_graph, len(semantic))].tolist()
        for node_idx in order:
            toks = cache["token_sets"][node_idx]
            lexical_gain = sum(token_weights[tok] for tok in set(query_tokens) & toks) / float(max(total_weight, 1e-8))
            candidates.append(
                {
                    "graph_index": ext_gi,
                    "node_index": node_idx,
                    "semantic": float(semantic[node_idx]),
                    "token_set": toks,
                    "lexical_gain": lexical_gain,
                }
            )
        if selected_graphs >= args.external_graph_k:
            break
    return candidates


def bridge_components(candidate_emb, selected_nodes, current_emb, component_map, bridge_sim):
    touched = set()
    for node_idx in selected_nodes:
        sim = safe_sim01(candidate_emb @ current_emb[node_idx])
        if sim >= bridge_sim and node_idx in component_map:
            touched.add(component_map[node_idx])
    return touched


def greedy_repair_cost(query_tokens, token_weights, selected_nodes, covered_tokens, component_map, components, current_cache, candidates, args):
    remaining_tokens = set(query_tokens) - set(covered_tokens)
    total_components = len(components)
    active_components = set(range(total_components))
    chosen = []
    repaired_tokens = set(covered_tokens)
    total_weight = sum(token_weights.values()) if token_weights else 1.0
    initial_weighted_coverage = sum(token_weights[tok] for tok in repaired_tokens) / float(max(total_weight, 1e-8))
    if len(remaining_tokens) <= args.max_uncovered_tokens and len(active_components) <= 1:
        return {
            "repair_cost": 0.0,
            "repair_nodes": 0,
            "residual_uncovered": 0.0,
            "components_remaining": int(len(active_components)),
            "repaired_token_coverage": float(len(repaired_tokens) / float(max(len(query_tokens), 1))),
            "repaired_weighted_token_coverage": float(initial_weighted_coverage),
            "chosen_candidates": "",
        }
    for step in range(args.max_repair_nodes):
        best = None
        for cand in candidates:
            if (cand["graph_index"], cand["node_index"]) in chosen:
                continue
            token_gain = sum(token_weights[tok] for tok in remaining_tokens & cand["token_set"]) / float(max(total_weight, 1e-8))
            touched = bridge_components(
                caches_node_emb(current_cache, cand),
                selected_nodes,
                current_cache["node_emb"],
                component_map,
                args.bridge_sim,
            )
            bridge_gain = 0.0
            if len(touched) >= 2:
                bridge_gain = float(len(touched) - 1) / float(max(total_components - 1, 1))
            elif len(touched) == 1 and len(active_components) > 1:
                bridge_gain = 0.25 / float(max(total_components - 1, 1))
            utility = 0.50 * token_gain + 0.30 * bridge_gain + 0.20 * cand["semantic"]
            if best is None or utility > best[0]:
                best = (utility, cand, touched, token_gain, bridge_gain)
        if best is None or best[0] <= 0.0:
            break
        _, cand, touched, _, _ = best
        chosen.append((cand["graph_index"], cand["node_index"]))
        repaired_tokens.update(cand["token_set"] & set(query_tokens))
        remaining_tokens = set(query_tokens) - repaired_tokens
        if len(touched) >= 2:
            merged = min(touched)
            active_components -= touched
            active_components.add(merged)
        if len(remaining_tokens) <= args.max_uncovered_tokens and len(active_components) <= 1:
            break
    residual_uncovered = sum(token_weights[tok] for tok in remaining_tokens) / float(max(total_weight, 1e-8))
    disconnected = max(len(active_components) - 1, 0)
    repair_cost = len(chosen) + residual_uncovered + args.component_penalty * disconnected
    return {
        "repair_cost": float(repair_cost),
        "repair_nodes": len(chosen),
        "residual_uncovered": float(residual_uncovered),
        "components_remaining": int(len(active_components)),
        "repaired_token_coverage": float(len(repaired_tokens) / float(max(len(query_tokens), 1))),
        "repaired_weighted_token_coverage": float(
            sum(token_weights[tok] for tok in repaired_tokens) / float(max(total_weight, 1e-8))
        ),
        "chosen_candidates": "|".join(f"{gi}:{ni}" for gi, ni in chosen),
    }


def caches_node_emb(current_cache, candidate):
    return node_embs_global[candidate["graph_index"]][candidate["node_index"]]


node_embs_global = []


def run(args):
    global node_embs_global
    start = time.time()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    print("[1/6] Loading LongMemEval-S subset", flush=True)
    raw = load_examples(args.limit)
    records = [build_memory_record(example, granularity=args.granularity) for example in raw]
    print(f"records={len(records)}", flush=True)

    print("[2/6] Loading encoder and encoding queries/nodes", flush=True)
    model = SentenceTransformer(args.model, local_files_only=True)
    q_emb = encode_texts(model, [record["question"] for record in records], args.batch_size)
    all_node_texts = []
    spans = []
    offset = 0
    for record in records:
        texts = [node["text"] for node in record["nodes"]]
        all_node_texts.extend(texts)
        spans.append((offset, offset + len(texts)))
        offset += len(texts)
    node_all = encode_texts(model, all_node_texts, args.batch_size)
    node_embs = [node_all[s:e] for s, e in spans]
    node_embs_global = node_embs
    graph_embs = [mean_pool(emb) for emb in node_embs]

    print("[3/6] Constructing LongMemEval pairs", flush=True)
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

    print("[4/6] Estimating minimal explanatory repair cost", flush=True)
    token_idf = build_token_idf(records)
    default_idf = float(np.mean(list(token_idf.values()))) if token_idf else 1.0
    caches = [build_graph_cache(record, emb, args.bridge_hops) for record, emb in zip(records, node_embs)]
    graph_support = query_graph_support(q_emb, node_embs, args.hard_top_k)
    pair_features = {}
    pair_meta = {}
    for idx, pair in enumerate(pairs, 1):
        qi, gi, typ = pair
        query_tokens = tokenize_query(records[qi])
        token_weights = weighted_token_mass(query_tokens, token_idf, default_idf)
        current_cache = caches[gi]
        selected, covered_tokens, semantic = greedy_support_frontier(
            query_tokens, token_weights, q_emb[qi], current_cache, args.frontier_k, args.novelty_floor
        )
        components, component_map = support_components(selected, current_cache, args.bridge_hops)
        candidates = external_candidates(qi, gi, query_tokens, token_weights, q_emb[qi], graph_support, node_embs, caches, args)
        repair = greedy_repair_cost(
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
        sims = node_embs[gi] @ q_emb[qi]
        energy = energy_score(q_emb[qi], node_embs[gi], args.temperature)
        maxsim = -float(np.max(sims))
        k = min(args.hard_top_k, len(sims))
        topk = -float(np.mean(np.sort(sims)[-k:]))
        pair_features[pair] = {
            "Energy": energy,
            "MaxSim": maxsim,
            "TopKMean": topk,
            "RepairCost": float(repair["repair_cost"]),
            "RepairAugFeatures": np.asarray(
                [
                    float(repair["repair_cost"]),
                    energy,
                    float(repair["residual_uncovered"]),
                    float(repair["components_remaining"]),
                ],
                dtype=np.float32,
            ),
        }
        pair_meta[pair] = {
            "query_record": records[qi]["question_id"],
            "graph_record": records[gi]["question_id"],
            "type": typ,
            "label": 0 if typ == "id" else 1,
            "query_token_count": len(query_tokens),
            "selected_frontier_nodes": len(selected),
            "initial_token_coverage": float(len(covered_tokens) / float(max(len(query_tokens), 1))),
            "initial_weighted_token_coverage": (
                sum(token_weights[tok] for tok in covered_tokens) / float(max(sum(token_weights.values()), 1e-8))
            ),
            "initial_component_count": len(components),
            "repair_cost": repair["repair_cost"],
            "repair_nodes": repair["repair_nodes"],
            "residual_uncovered": repair["residual_uncovered"],
            "components_remaining": repair["components_remaining"],
            "repaired_token_coverage": repair["repaired_token_coverage"],
            "repaired_weighted_token_coverage": repair["repaired_weighted_token_coverage"],
            "chosen_candidates": repair["chosen_candidates"],
            "energy": energy,
            "max_sim": -maxsim,
            "topk_sim_mean": -topk,
        }
        if idx % 50 == 0:
            print(f"  repaired {idx}/{len(pairs)}", flush=True)

    val_x = np.vstack([pair_features[p]["RepairAugFeatures"] for p in val_pairs])
    val_y = np.asarray([0 if p[2] == "id" else 1 for p in val_pairs], dtype=np.int64)
    repair_aug = fit_lr(val_x, val_y)

    print("[5/6] Evaluating repair-cost probe", flush=True)
    labels = []
    types = []
    method_scores = {"Energy": [], "MaxSim": [], "TopKMean": [], "RepairCost": [], "RepairAugmented": []}
    pair_rows = []
    for idx, pair in enumerate(test_pairs, 1):
        labels.append(0 if pair[2] == "id" else 1)
        types.append(pair[2])
        feats = pair_features[pair]
        method_scores["Energy"].append(feats["Energy"])
        method_scores["MaxSim"].append(feats["MaxSim"])
        method_scores["TopKMean"].append(feats["TopKMean"])
        method_scores["RepairCost"].append(feats["RepairCost"])
        method_scores["RepairAugmented"].append(lr_scores(repair_aug, feats["RepairAugFeatures"].reshape(1, -1))[0])
        row = {"pair_index": idx}
        row.update(pair_meta[pair])
        row["repair_augmented"] = method_scores["RepairAugmented"][-1]
        pair_rows.append(row)
    rows = evaluate(labels, types, method_scores)
    for row in rows:
        print(row, flush=True)

    print("[6/6] Writing outputs", flush=True)
    suffix = (
        f"longmemeval_repair_cost_probe_{args.granularity}_seed{args.seed}_"
        f"limit{args.limit}_frontier{args.frontier_k}_graphs{args.external_graph_k}"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / f"{suffix}_results.csv", rows)
    write_csv(OUT_DIR / f"{suffix}_pair_scores.csv", pair_rows)
    write_csv(OUT_DIR / "longmemeval_repair_cost_probe_results.csv", rows)
    write_csv(OUT_DIR / "longmemeval_repair_cost_probe_pair_scores.csv", pair_rows)
    config = vars(args).copy()
    config.update(
        {
            "source": str(RAW_PATH.relative_to(ROOT)),
            "records": len(records),
            "pairs": len(pairs),
            "val_pairs": len(val_pairs),
            "test_pairs": len(test_pairs),
            "pair_type_counts": dict(Counter(t for _, _, t in pairs)),
            "probe_note": (
                "RepairCost is a developmental probe that scores a query-graph pair by the minimum "
                "number of non-redundant external support nodes needed to cover the query facets and "
                "merge disconnected support frontier components."
            ),
            "runtime_sec": time.time() - start,
        }
    )
    (OUT_DIR / f"{suffix}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUT_DIR / "longmemeval_repair_cost_probe_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "repair_cost_probe_metadata.json").write_text(
        json.dumps(
            {
                "source": str(RAW_PATH.relative_to(ROOT)),
                "records": len(records),
                "granularity": args.granularity,
                "limit": args.limit,
                "seed": args.seed,
                "probe": "minimal_explanatory_repair_cost",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"runtime_sec={config['runtime_sec']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--granularity", choices=["turn", "session", "hybrid"], default="hybrid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pairs-per-record", type=int, default=1)
    parser.add_argument("--close-threshold", type=float, default=0.55)
    parser.add_argument("--far-threshold", type=float, default=0.25)
    parser.add_argument("--hard-top-k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--frontier-k", type=int, default=5)
    parser.add_argument("--novelty-floor", type=float, default=0.15)
    parser.add_argument("--bridge-hops", type=int, default=3)
    parser.add_argument("--external-graph-k", type=int, default=4)
    parser.add_argument("--candidate-per-graph", type=int, default=8)
    parser.add_argument("--bridge-sim", type=float, default=0.75)
    parser.add_argument("--max-repair-nodes", type=int, default=4)
    parser.add_argument("--max-uncovered-tokens", type=int, default=0)
    parser.add_argument("--component-penalty", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
