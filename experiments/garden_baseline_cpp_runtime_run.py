"""Measure the five OOD baselines on the same real C++ workload path as GARDEN."""
from __future__ import annotations

import argparse
import csv
import json
import struct
import shutil
import subprocess
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_protocol_validation_run import select_split_indices, snapshot_node_ids

ROOT = Path(__file__).resolve().parents[1]
CPP_SRC = ROOT / "src" / "cpp" / "garden_baseline_runtime.cpp"
CPP_EXE = CPP_SRC.with_suffix(".exe")
OUT_DIR = ROOT / "results" / "cpp-runtime"


def compiler_path() -> str:
    found = shutil.which("g++")
    if found:
        return found
    raise RuntimeError("g++ is required for the baseline runtime")


def compile_runtime(force: bool) -> None:
    if CPP_EXE.exists() and not force and CPP_EXE.stat().st_mtime >= CPP_SRC.stat().st_mtime:
        return
    proc = subprocess.run([compiler_path(), "-O3", "-march=native", "-std=c++17", "-fopenmp", str(CPP_SRC), "-o", str(CPP_EXE)], cwd=ROOT, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"baseline C++ compile failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


def encode(model, texts: list[str], batch_size: int) -> np.ndarray:
    if not texts:
        raise ValueError("Cannot encode an empty real-text list")
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


def write_vector(out, vector: np.ndarray) -> None:
    np.asarray(vector, dtype=np.float32).tofile(out)


def build_reference_payload(bundle, model, args, path: Path) -> dict[str, int]:
    train_indices = select_split_indices(bundle, "train", None)
    train_id_indices = [i for i in train_indices if bundle.records[i].label.value == "id"]
    if len(train_id_indices) < args.k:
        raise ValueError(f"{bundle.name}: fewer than k train-ID query references")
    raw = encode(model, [bundle.records[i].query for i in train_id_indices], args.batch_size)
    memory_ids = sorted({node_id for i in train_indices for node_id in snapshot_node_ids(bundle, i)})
    if len(memory_ids) < 2:
        raise ValueError(f"{bundle.name}: too few train-visible memory nodes for PCA")
    memory = encode(model, [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in memory_ids], args.batch_size)
    pca_dim = min(args.pca_components, memory.shape[1], len(memory) - 1)
    pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=args.seed).fit(memory)
    projected = pca.transform(raw).astype(np.float32)
    cov = LedoitWolf().fit(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Ref payload already exists; refusing overwrite: {path}")
    with path.open("wb") as out:
        out.write(b"GBRF0001")
        out.write(struct.pack("<III", raw.shape[1], raw.shape[0], pca_dim))
        write_vector(out, raw); write_vector(out, projected)
        write_vector(out, pca.mean_); write_vector(out, pca.components_)
        write_vector(out, cov.location_); write_vector(out, cov.precision_)
    return {"train_id_queries": len(train_id_indices), "train_visible_nodes": len(memory_ids), "pca_dim": pca_dim}


def existing_garden_workload(dataset: str, config_path: Path) -> tuple[Path, dict[str, object]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = [row for row in config["datasets"] if row["dataset"].lower().replace("-", "") == dataset.lower().replace("-", "")]
    if len(rows) != 1:
        raise ValueError(f"Expected one runtime workload for {dataset}, found {len(rows)}")
    metadata = rows[0]
    workload = ROOT / metadata["workload_file"]
    if not workload.exists():
        raise FileNotFoundError(f"Missing runtime workload: {workload}")
    return workload, metadata


def run_dataset(name: str, model, args) -> list[dict[str, object]]:
    bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
    workload, meta = existing_garden_workload(name, Path(args.runtime_config))
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    stem = OUT_DIR / f"garden_baseline_cpp_{name}_seed{args.seed}_validation{suffix}"
    refs = stem.with_name(stem.name + "_refs.bin")
    per_query = stem.with_name(stem.name + "_per_query.csv")
    for path in (refs, per_query):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing runtime artifact: {path}")
    ref_meta = build_reference_payload(bundle, model, args, refs)
    proc = subprocess.run([str(CPP_EXE), "--input", str(workload), "--refs", str(refs), "--output", str(per_query), "--threads", str(args.threads), "--k", str(args.k), "--temperature", str(args.temperature)], cwd=ROOT, text=True, capture_output=True)
    (stem.with_name(stem.name + "_stdout.log")).write_text(proc.stdout, encoding="utf-8")
    (stem.with_name(stem.name + "_stderr.log")).write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"C++ baseline runtime failed for {name}: {proc.stderr}")
    rows = list(csv.DictReader(per_query.open(encoding="utf-8", newline="")))
    expected_queries = int(meta["queries"])
    if len(rows) != expected_queries * 5:
        raise ValueError(f"{name}: expected {expected_queries * 5} rows, got {len(rows)}")
    summary = []
    for method in ("PCA-kNN", "Retrieval-Energy", "kNN-IDQuery", "Mahalanobis-shrinkage", "MaxSim"):
        selected = [r for r in rows if r["method"] == method]
        summary.append({"dataset": name, "split": args.split, "method": method, "queries": len(selected), "mean_latency_us": float(np.mean([float(r["elapsed_us"]) for r in selected])), "p95_latency_us": float(np.percentile([float(r["elapsed_us"]) for r in selected], 95)), "threads": args.threads, "k": args.k, "temperature": args.temperature, "reference_queries": ref_meta["train_id_queries"], "train_visible_nodes": ref_meta["train_visible_nodes"], "workload": str(workload.relative_to(ROOT))})
    print(f"{name}: reused={workload.name} queries={expected_queries} methods=5 refs={ref_meta['train_id_queries']} nodes={ref_meta['train_visible_nodes']}", flush=True)
    return summary


def run(args) -> None:
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    compile_runtime(args.force_compile)
    model = SentenceTransformer(args.model, local_files_only=True)
    summary = []
    for name in names:
        summary.extend(run_dataset(name, model, args))
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    out = OUT_DIR / f"garden_baseline_cpp_runtime_summary_seed{args.seed}{suffix}.csv"
    if out.exists():
        raise FileExistsError(f"Refusing overwrite: {out}")
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f"wrote {out} rows={len(summary)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="2wikimultihopqa,fever,hotpotqa,iirc,locomo,longmemeval,multifc,multihoprag,musique")
    parser.add_argument("--runtime-config", required=True, help="Runtime configuration JSON generated by garden_query_runtime_run.py")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--locomo-task", default="all")
    parser.add_argument("--locomo-granularity", default="turn")
    parser.add_argument("--locomo-prefix-session", type=int, default=None)
    parser.add_argument("--locomo-limit-queries", type=int, default=None)
    parser.add_argument("--longmemeval-limit", type=int, default=None)
    parser.add_argument("--longmemeval-granularity", default="turn")
    parser.add_argument("--longmemeval-seed", type=int, default=13)
    parser.add_argument("--longmemeval-memory-fraction", type=float, default=0.65)
    parser.add_argument("--multihoprag-limit-queries", type=int, default=None)
    parser.add_argument("--multihoprag-memory-fraction", type=float, default=0.65)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--force-compile", action="store_true")
    parser.add_argument("--output-tag", default="")
    run(parser.parse_args())
