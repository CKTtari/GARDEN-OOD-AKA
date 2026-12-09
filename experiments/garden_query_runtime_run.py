import argparse
import csv
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer

import fever_external_acquisition_run as fever
import locomo_ood_detection_run as locomo
import longmemeval_ood_detection_run as longmem
import longmemeval_unified_ood_detection_run as longmem_unified
import multihoprag_ood_acquisition_run as multihop


ROOT = Path(__file__).resolve().parents[1]
CPP_SRC = ROOT / "src" / "cpp" / "garden_query_runtime.cpp"
CPP_EXE = ROOT / "src" / "cpp" / "garden_query_runtime.exe"
OUT_DIR = ROOT / "results"
RUNTIME_DIR = OUT_DIR / "cpp-runtime"
TEX_DATA = ROOT / "results"

RELATION_CODES = {
    "temporal_next": 1,
    "session_next": 2,
    "turn_next": 3,
    "contains": 4,
    "belongs_to": 5,
    "keyword_bridge": 6,
    "category_next": 7,
    "source_next": 8,
}

CANDIDATE_RELATIONS = {
    "keyword_bridge",
    "title_mention",
    "semantic_neighbor",
    "lexical_overlap",
    "hyperlink_stub",
}


def unique_path(path):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path
    except PermissionError:
        alt = unique_path(path)
        with alt.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def read_csv_rows(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merge_rows_by_dataset(existing_rows, new_rows):
    order = ["LongMemEval", "LoCoMo", "MultiHop-RAG", "FEVER"]
    by_dataset = {row["dataset"]: dict(row) for row in existing_rows}
    for row in new_rows:
        by_dataset[row["dataset"]] = dict(row)
    ordered = [by_dataset[name] for name in order if name in by_dataset]
    ordered.extend(row for name, row in sorted(by_dataset.items()) if name not in order)
    return ordered


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as f:
            f.write(text)
        return path
    except PermissionError:
        alt = unique_path(path)
        with alt.open("w", encoding="utf-8") as f:
            f.write(text)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def merge_metadata_by_dataset(existing_path, metadata):
    if existing_path.exists():
        try:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    else:
        existing = {}
    order = ["LongMemEval", "LoCoMo", "MultiHop-RAG", "FEVER"]
    by_dataset = {row["dataset"]: row for row in existing.get("datasets", []) if "dataset" in row}
    for row in metadata.get("datasets", []):
        by_dataset[row["dataset"]] = row
    metadata["datasets"] = [by_dataset[name] for name in order if name in by_dataset]
    metadata["datasets"].extend(row for name, row in sorted(by_dataset.items()) if name not in order)
    metadata["runtime"]["datasets"] = [
        {
            "LongMemEval": "longmemeval",
            "LoCoMo": "locomo",
            "MultiHop-RAG": "multihoprag",
            "FEVER": "fever",
        }.get(row["dataset"], row["dataset"].lower())
        for row in metadata["datasets"]
    ]
    return metadata


def compiler_path():
    found = shutil.which("g++")
    if found:
        return found
    raise RuntimeError("g++ is required for the C++ runtime but was not found.")


def compile_runtime(force=False):
    if not CPP_SRC.exists():
        raise FileNotFoundError(f"Missing C++ runtime source: {CPP_SRC}")
    if CPP_EXE.exists() and not force and CPP_EXE.stat().st_mtime >= CPP_SRC.stat().st_mtime:
        return CPP_EXE
    CPP_EXE.parent.mkdir(parents=True, exist_ok=True)
    cmd = [compiler_path(), "-O3", "-march=native", "-std=c++17", "-fopenmp", str(CPP_SRC), "-o", str(CPP_EXE)]
    print("Compiling C++ query runtime", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ runtime compile failed.\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return CPP_EXE


def write_string(f, value):
    data = str(value).encode("utf-8")
    f.write(struct.pack("<I", len(data)))
    f.write(data)


def graph_edges(record):
    rows = []
    for u, v, data in record["graph"].edges(data=True):
        relation = str(data.get("rel", ""))
        if relation in CANDIDATE_RELATIONS:
            continue
        rel = RELATION_CODES.get(relation, 0)
        rows.append((int(u), int(v), int(rel)))
    return rows


def write_workload(path, graphs, queries, dim):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"GDRT0001")
        f.write(struct.pack("<III", int(dim), len(graphs), len(queries)))
        for graph in graphs:
            emb = np.ascontiguousarray(graph["emb"], dtype=np.float32)
            if emb.ndim != 2 or emb.shape[1] != dim:
                raise ValueError(f"Graph {graph['name']} embedding shape {emb.shape} does not match dim={dim}.")
            edges = graph_edges(graph["record"])
            write_string(f, graph["name"])
            f.write(struct.pack("<II", int(emb.shape[0]), len(edges)))
            emb.tofile(f)
            for u, v, rel in edges:
                f.write(struct.pack("<iii", u, v, rel))
        for query in queries:
            emb = np.ascontiguousarray(query["emb"], dtype=np.float32).reshape(-1)
            if emb.shape[0] != dim:
                raise ValueError(f"Query {query['id']} embedding dim {emb.shape[0]} does not match dim={dim}.")
            write_string(f, query["id"])
            f.write(struct.pack("<Ii", int(query["graph_index"]), int(query.get("label", -1))))
            emb.tofile(f)
    return path


def read_workload_summary(path, dataset_key, args):
    labels = {
        "longmemeval": "LongMemEval",
        "locomo": "LoCoMo",
        "multihoprag": "MultiHop-RAG",
        "fever": "FEVER",
    }
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"GDRT0001":
            raise ValueError(f"Invalid runtime workload magic in {path}")
        dim, graph_count, query_count = struct.unpack("<III", f.read(12))
        nodes = 0
        edges = 0
        graph_names = []
        for _ in range(graph_count):
            (name_len,) = struct.unpack("<I", f.read(4))
            name = f.read(name_len).decode("utf-8")
            n, m = struct.unpack("<II", f.read(8))
            nodes += int(n)
            edges += int(m)
            graph_names.append(name)
            f.seek(int(n) * int(dim) * 4 + int(m) * 12, os.SEEK_CUR)
        for _ in range(query_count):
            (query_len,) = struct.unpack("<I", f.read(4))
            f.seek(query_len + 8 + int(dim) * 4, os.SEEK_CUR)
        if f.tell() != path.stat().st_size:
            raise ValueError(f"Runtime workload was not fully consumed: {path}")
    meta = {
        "dataset": labels.get(dataset_key, dataset_key),
        "queries": int(query_count),
        "nodes": int(nodes),
        "edges": int(edges),
        "graphs": int(graph_count),
        "dim": int(dim),
        "graph_names": graph_names[:5],
        "workload_reused": True,
    }
    if dataset_key == "longmemeval":
        meta.update(
            {
                "protocol": "unified_memory",
                "records": int(query_count),
                "granularity": args.longmemeval_granularity,
                "memory_fraction": args.longmemeval_memory_fraction,
                "seed": args.longmemeval_seed,
            }
        )
    return meta


def encode_graph_nodes(model, records, batch_size):
    texts = []
    spans = []
    start = 0
    for record in records:
        node_texts = [node["text"] for node in record["nodes"]]
        if not node_texts:
            raise ValueError(f"Graph {record.get('question_id', record.get('scene_id', 'unknown'))} has no node text.")
        texts.extend(node_texts)
        spans.append((start, start + len(node_texts)))
        start += len(node_texts)
    all_emb = longmem.encode_texts(model, texts, batch_size)
    return [all_emb[s:e].astype(np.float32) for s, e in spans]


def longmemeval_workload(args, model):
    examples = longmem.load_examples(args.longmemeval_limit)
    records = [longmem.build_memory_record(ex, granularity=args.longmemeval_granularity) for ex in examples]
    q_emb = longmem.encode_texts(model, [record["question"] for record in records], args.batch_size)
    node_embs = encode_graph_nodes(model, records, args.batch_size)
    memory_indices, external_indices = longmem_unified.split_record_indices(
        len(records), args.longmemeval_seed, args.longmemeval_memory_fraction
    )
    current_record, current_node_emb = longmem_unified.combine_records(records, node_embs, memory_indices)
    memory_set = set(memory_indices)
    graphs = [{"name": "longmemeval_unified_memory", "record": current_record, "emb": current_node_emb}]
    queries = [
        {"id": record["question_id"], "graph_index": 0, "label": 0 if i in memory_set else 1, "emb": q_emb[i]}
        for i, record in enumerate(records)
    ]
    meta = {
        "dataset": "LongMemEval",
        "protocol": "unified_memory",
        "records": len(records),
        "memory_records": len(memory_indices),
        "external_records": len(external_indices),
        "queries": len(queries),
        "nodes": int(len(current_record["nodes"])),
        "edges": int(current_record["graph"].number_of_edges()),
        "granularity": args.longmemeval_granularity,
        "memory_fraction": args.longmemeval_memory_fraction,
        "seed": args.longmemeval_seed,
    }
    return graphs, queries, meta


def locomo_workload(args, model):
    tasks = locomo.selected_tasks(args.locomo_task)
    corpus = locomo.load_locomo_task(tasks[0])[1]
    records, scene_to_idx, corpus_to_node = locomo.build_scene_records(
        corpus, args.locomo_granularity, max_session=args.locomo_prefix_session
    )
    query_records, qrel_audit = locomo.build_queries(
        tasks,
        records,
        scene_to_idx,
        corpus_to_node,
        args.locomo_limit_queries,
        prefix_session=args.locomo_prefix_session,
    )
    if qrel_audit["invalid_qrel_count"]:
        print(f"LoCoMo qrel audit: {qrel_audit}", flush=True)
    q_emb = longmem.encode_texts(model, [record["question"] for record in query_records], args.batch_size)
    node_embs = encode_graph_nodes(model, records, args.batch_size)
    graphs = [{"name": record["scene_id"], "record": record, "emb": emb} for record, emb in zip(records, node_embs)]
    queries = [
        {
            "id": record["question_id"],
            "graph_index": int(record["graph_index"]),
            "label": 0 if record.get("label_type") == "id" else 1,
            "emb": q_emb[i],
        }
        for i, record in enumerate(query_records)
    ]
    meta = {
        "dataset": "LoCoMo",
        "tasks": tasks,
        "scenes": len(records),
        "queries": len(queries),
        "nodes": int(sum(len(record["nodes"]) for record in records)),
        "edges": int(sum(record["graph"].number_of_edges() for record in records)),
        "granularity": args.locomo_granularity,
        "prefix_session": args.locomo_prefix_session,
    }
    return graphs, queries, meta


def multihoprag_workload(args, model):
    multihop.raw_requirements()
    corpus_docs = multihop.load_corpus()
    corpus_by_title = {doc["title"]: doc for doc in corpus_docs}
    query_time = max(doc["published_at"] for doc in corpus_docs) + multihop.timedelta(days=1)
    queries, skipped_null, raw_query_count = multihop.load_queries(corpus_by_title, query_time)
    if args.multihoprag_limit_queries is not None:
        queries = queries[: args.multihoprag_limit_queries]
    memory_docs, external_docs = multihop.split_memory_by_time(corpus_docs, args.multihoprag_memory_fraction)
    memory_titles = {doc["title"] for doc in memory_docs}
    query_records = multihop.attach_labels(queries, memory_titles)
    memory_record = multihop.build_article_graph(memory_docs, "multihoprag_memory")
    q_emb = longmem.encode_texts(model, [record["question"] for record in query_records], args.batch_size)
    all_doc_emb = longmem.encode_texts(model, [doc["embedding_text"] for doc in corpus_docs], args.batch_size)
    doc_emb_by_title = {doc["title"]: all_doc_emb[i] for i, doc in enumerate(corpus_docs)}
    memory_emb = np.vstack([doc_emb_by_title[node["title"]] for node in memory_record["nodes"]]).astype(np.float32)
    graphs = [{"name": memory_record["question_id"], "record": memory_record, "emb": memory_emb}]
    queries_out = [
        {"id": record["question_id"], "graph_index": 0, "label": int(record["ood_label"]), "emb": q_emb[i]}
        for i, record in enumerate(query_records)
    ]
    meta = {
        "dataset": "MultiHop-RAG",
        "raw_queries": raw_query_count,
        "skipped_null": skipped_null,
        "queries": len(queries_out),
        "corpus_docs": len(corpus_docs),
        "memory_docs": len(memory_docs),
        "external_docs": len(external_docs),
        "nodes": len(memory_record["nodes"]),
        "edges": memory_record["graph"].number_of_edges(),
        "memory_fraction": args.multihoprag_memory_fraction,
    }
    return graphs, queries_out, meta


def fever_workload(args, model):
    fever.raw_requirements()
    train_claims = fever.load_claims(fever.TRAIN_PATH)
    dev_claims = fever.load_claims(fever.DEV_PATH, args.fever_limit_claims)
    memory_pages, page_counts = fever.select_memory_pages(train_claims, args.fever_memory_page_budget)
    _, test_indices = fever.split_indices(len(dev_claims), args.fever_seed, args.fever_val_ratio)
    sorted_pages = sorted(memory_pages, key=lambda page: (-page_counts[page], page))
    nodes = [{"text": fever.title_text(page), "page_id": page} for page in sorted_pages]
    page_to_idx = {node["page_id"]: idx for idx, node in enumerate(nodes)}

    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(nodes)))
    for idx in range(len(nodes) - 1):
        graph.add_edge(idx, idx + 1, rel="source_next")

    last_for_term = {}
    for idx, page in enumerate(sorted_pages):
        terms = sorted(set(fever.tokenize(fever.title_text(page))))[: args.fever_title_terms]
        added = 0
        for term in terms:
            prev = last_for_term.get(term)
            if prev is not None and prev != idx:
                graph.add_edge(prev, idx, rel="keyword_bridge")
                graph.add_edge(idx, prev, rel="keyword_bridge")
                added += 2
            last_for_term[term] = idx
            if added >= args.fever_keyword_edges_per_page:
                break

    node_emb = longmem.encode_texts(model, [node["text"] for node in nodes], args.batch_size).astype(np.float32)
    test_sorted = sorted(test_indices)
    q_emb = longmem.encode_texts(model, [dev_claims[i]["claim"] for i in test_sorted], args.batch_size)
    queries = []
    for out_idx, claim_idx in enumerate(test_sorted):
        claim = dev_claims[claim_idx]
        label = 1 if fever.claim_label_type(claim, memory_pages) == "external_ood" else 0
        queries.append({"id": str(claim["id"]), "graph_index": 0, "label": label, "emb": q_emb[out_idx]})

    record = {"question_id": "fever_memory", "nodes": nodes, "graph": graph}
    graphs = [{"name": "fever_memory", "record": record, "emb": node_emb}]
    meta = {
        "dataset": "FEVER",
        "claims": len(dev_claims),
        "queries": len(queries),
        "nodes": len(nodes),
        "edges": graph.number_of_edges(),
        "memory_page_budget": args.fever_memory_page_budget,
        "val_ratio": args.fever_val_ratio,
        "page_rank_edges": max(len(nodes) - 1, 0),
        "keyword_bridge_edges": graph.number_of_edges() - max(len(nodes) - 1, 0),
    }
    return graphs, queries, meta


def run_cpp_runtime(dataset, workload_path, run_id, args):
    output_path = RUNTIME_DIR / f"garden_cpp_runtime_{dataset}_{run_id}_per_query.csv"
    cmd = [
        str(CPP_EXE),
        "--input",
        str(workload_path),
        "--output",
        str(output_path),
        "--anchor-k",
        str(args.anchor_k),
        "--cutoff",
        str(args.cutoff),
        "--candidate-degree",
        str(args.candidate_degree),
        "--ef-search",
        str(args.ef_search),
        "--lsh-bits",
        str(args.lsh_bits),
        "--lsh-tables",
        str(args.lsh_tables),
        "--lsh-probe-radius",
        str(args.lsh_probe_radius),
        "--temperature",
        str(args.temperature),
        "--edge-policy",
        args.edge_policy,
        "--structure-score",
        args.structure_score,
        "--threads",
        str(args.threads),
    ]
    print(f"Running C++ runtime for {dataset}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ runtime failed for {dataset}.\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return output_path


def summarize_per_query(path, meta, args):
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"C++ runtime produced no rows: {path}")
    elapsed_us = np.asarray([float(row["elapsed_us"]) for row in rows], dtype=np.float64)
    candidates = np.asarray([float(row["candidate_count"]) for row in rows], dtype=np.float64)
    index_edges = np.asarray([float(row["index_edges_visited"]) for row in rows], dtype=np.float64)
    graph_edges = np.asarray([float(row["graph_edges_visited"]) for row in rows], dtype=np.float64)
    return {
        "dataset": meta["dataset"],
        "queries": len(rows),
        "memory_nodes": int(meta["nodes"]),
        "memory_edges": int(meta["edges"]),
        "total_runtime_sec": float(elapsed_us.sum() / 1e6),
        "mean_latency_ms": float(elapsed_us.mean() / 1000.0),
        "p95_latency_ms": float(np.percentile(elapsed_us, 95) / 1000.0),
        "mean_candidate_count": float(candidates.mean()),
        "mean_index_edges_visited": float(index_edges.mean()),
        "mean_graph_edges_visited": float(graph_edges.mean()),
        "anchor_k": args.anchor_k,
        "cutoff": args.cutoff,
        "candidate_degree": args.candidate_degree,
        "ef_search": args.ef_search,
        "edge_policy": args.edge_policy,
        "structure_score": args.structure_score,
        "per_query_file": str(path.relative_to(ROOT)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["longmemeval", "locomo", "multihoprag", "fever"], default=["longmemeval", "locomo", "multihoprag", "fever"])
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--force-compile", action="store_true")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--reuse-workloads", action="store_true")
    parser.add_argument("--anchor-k", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument("--candidate-degree", type=int, default=16)
    parser.add_argument("--ef-search", type=int, default=96)
    parser.add_argument("--lsh-bits", type=int, default=14)
    parser.add_argument("--lsh-tables", type=int, default=4)
    parser.add_argument("--lsh-probe-radius", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--edge-policy", choices=["typed", "untyped", "temporal_only", "relation_only"], default="typed")
    parser.add_argument("--structure-score", choices=["local_absence", "local_gap", "dispersion", "hybrid"], default="local_absence")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--longmemeval-granularity", choices=["turn", "session", "hybrid"], default="turn")
    parser.add_argument("--longmemeval-limit", type=int, default=None)
    parser.add_argument("--longmemeval-memory-fraction", type=float, default=0.65)
    parser.add_argument("--longmemeval-seed", type=int, default=13)
    parser.add_argument("--locomo-task", choices=["single_hop", "multi_hop", "both"], default="both")
    parser.add_argument("--locomo-granularity", choices=["turn", "session", "hybrid"], default="hybrid")
    parser.add_argument("--locomo-prefix-session", type=int, default=15)
    parser.add_argument("--locomo-limit-queries", type=int, default=None)
    parser.add_argument("--multihoprag-memory-fraction", type=float, default=0.65)
    parser.add_argument("--multihoprag-limit-queries", type=int, default=None)
    parser.add_argument("--fever-memory-page-budget", type=int, default=10000)
    parser.add_argument("--fever-limit-claims", type=int, default=None)
    parser.add_argument("--fever-val-ratio", type=float, default=0.7)
    parser.add_argument("--fever-seed", type=int, default=13)
    parser.add_argument("--fever-title-terms", type=int, default=8)
    parser.add_argument("--fever-keyword-edges-per-page", type=int, default=6)
    args = parser.parse_args()

    if not args.allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    run_id = args.run_id or time.strftime("run_%Y%m%d_%H%M%S")
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    compile_runtime(force=args.force_compile)
    if args.compile_only:
        print(f"Compiled C++ runtime: {CPP_EXE}", flush=True)
        return

    model = None
    if not args.reuse_workloads:
        print("[1/3] Loading sentence encoder for runtime workload export", flush=True)
        model = SentenceTransformer(args.model, local_files_only=not args.allow_model_download)
    else:
        print("[1/3] Reusing existing runtime workload binaries when available", flush=True)
    builders = {
        "longmemeval": longmemeval_workload,
        "locomo": locomo_workload,
        "multihoprag": multihoprag_workload,
        "fever": fever_workload,
    }
    summary_rows = []
    metadata = {"run_id": run_id, "model": args.model, "datasets": [], "runtime": vars(args)}
    for dataset in args.datasets:
        print(f"[2/3] Preparing real workload for {dataset}", flush=True)
        workload_path = RUNTIME_DIR / f"garden_cpp_runtime_{dataset}_{run_id}.bin"
        if args.reuse_workloads and workload_path.exists():
            print(f"  reusing workload: {workload_path}", flush=True)
            meta = read_workload_summary(workload_path, dataset, args)
        else:
            if model is None:
                print("  workload missing; loading sentence encoder for export", flush=True)
                model = SentenceTransformer(args.model, local_files_only=not args.allow_model_download)
            graphs, queries, meta = builders[dataset](args, model)
            dim = int(np.asarray(queries[0]["emb"]).reshape(-1).shape[0])
            write_workload(workload_path, graphs, queries, dim)
        per_query = run_cpp_runtime(dataset, workload_path, run_id, args)
        summary_rows.append(summarize_per_query(per_query, meta, args))
        meta["workload_file"] = str(workload_path.relative_to(ROOT))
        meta["per_query_file"] = str(per_query.relative_to(ROOT))
        metadata["datasets"].append(meta)

    print("[3/3] Writing C++ runtime summaries", flush=True)
    summary_path = write_rows(RUNTIME_DIR / f"garden_cpp_runtime_latency_results_{run_id}.csv", summary_rows)
    config_path = write_text(RUNTIME_DIR / f"garden_cpp_runtime_latency_config_{run_id}.json", json.dumps(metadata, indent=2))
    if args.promote:
        promoted_summary_path = TEX_DATA / "garden_cpp_runtime_latency_results.csv"
        promoted_config_path = TEX_DATA / "garden_cpp_runtime_latency_config.json"
        promoted_rows = merge_rows_by_dataset(read_csv_rows(promoted_summary_path), summary_rows)
        promoted_metadata = merge_metadata_by_dataset(promoted_config_path, metadata)
        promoted_summary = write_rows(promoted_summary_path, promoted_rows)
        promoted_config = write_text(promoted_config_path, json.dumps(promoted_metadata, indent=2))
        print(f"Promoted runtime summary to {promoted_summary} and {promoted_config}", flush=True)
    print(f"Wrote runtime summary to {summary_path}", flush=True)
    print(f"Wrote runtime config to {config_path}", flush=True)


if __name__ == "__main__":
    main()
