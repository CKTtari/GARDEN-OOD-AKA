"""Qwen3 downstream runner for protocol records.

This runner implements memory-bound downstream comparisons: Memory-RAG,
GARDEN, Memory-FLARE, and a transparent GraphRAG-local view. Unsupported
baselines fail explicitly instead of silently becoming another method.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import zipfile
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

from garden_dataset_adapters import load_extension_bundle

ROOT = Path(__file__).resolve().parents[1]
TOK = re.compile(r"[a-z0-9]+")
METHODS = {"memory-rag", "garden", "flare", "graphrag"}


def norm(text: object) -> str:
    return " ".join(TOK.findall(str(text).lower()))


def f1_score(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def canonical_answer(dataset: str, answer: str) -> str:
    """Map FEVER free-form generations to the released three-way label."""
    if dataset != "fever":
        return answer
    upper = answer.upper()
    if "NOT ENOUGH INFO" in upper or "INSUFFICIENT EVIDENCE" in upper:
        return "NOT ENOUGH INFO"
    if "REFUTES" in upper or "REFUTED" in upper:
        return "REFUTES"
    if "SUPPORTS" in upper or "SUPPORTED" in upper:
        return "SUPPORTS"
    return answer


def deterministic_sample(records, split_ids, n: int, seed: int):
    selected = [r for r in records if r.record_id in set(split_ids)]
    if n >= len(selected):
        return sorted(selected, key=lambda r: r.record_id)
    ranked = sorted(
        selected,
        key=lambda r: hashlib.blake2b(f"{seed}:{r.record_id}".encode(), digest_size=16).digest(),
    )
    return ranked[:n]


def build_inverted(nodes):
    inverted = {}
    for node_id, node in nodes.items():
        for token in set(TOK.findall(str(node.get("text", node.get("title", ""))).lower())):
            inverted.setdefault(token, []).append(node_id)
    return inverted


def retrieve(query, node_ids, nodes, inverted, top_k):
    q = set(TOK.findall(query.lower()))
    candidates = set(node_ids)
    for token in q:
        candidates.update(inverted.get(token, []))
    scored = []
    for node_id in candidates:
        node = nodes.get(node_id)
        if node is None:
            continue
        text = str(node.get("text", node.get("title", "")))
        terms = set(TOK.findall(text.lower()))
        overlap = len(q & terms)
        if overlap:
            scored.append((overlap / max(len(q), 1), node_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [node_id for _, node_id in scored[:top_k]]


def rank_candidates(query, candidate_ids, nodes, top_k):
    """Rank only the supplied graph-local candidates.

    This is intentionally separate from ``retrieve``: the latter expands a
    lexical query through the global inverted index and is therefore not a
    valid local-search operator for GraphRAG's one-hop subgraph.
    """
    q = set(TOK.findall(query.lower()))
    scored = []
    for node_id in set(candidate_ids):
        node = nodes.get(node_id)
        if node is None:
            continue
        terms = set(TOK.findall(str(node.get("text", node.get("title", ""))).lower()))
        overlap = len(q & terms)
        if overlap:
            scored.append((overlap / max(len(q), 1), node_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [node_id for _, node_id in scored[:top_k]]


class BM25Index:
    """Deterministic BM25 proposal index over the real graph nodes."""
    def __init__(self, nodes: dict[str, dict[str, object]]):
        self.tokens = {}
        self.df = Counter()
        self.postings = {}
        total_len = 0
        for node_id, node in nodes.items():
            toks = TOK.findall(str(node.get("text", node.get("title", ""))).lower())
            self.tokens[node_id] = toks
            total_len += len(toks)
            self.df.update(set(toks))
            for token in set(toks):
                self.postings.setdefault(token, set()).add(node_id)
        self.n = max(len(self.tokens), 1)
        self.avgdl = total_len / self.n

    def rank(self, query: str, candidate_ids, top_k: int):
        q = TOK.findall(query.lower())
        qtf = Counter(q)
        matching = set()
        for term in qtf:
            matching.update(self.postings.get(term, ()))
        candidates = sorted(set(candidate_ids) & matching)
        scored = []
        for node_id in candidates:
            doc = self.tokens.get(node_id, [])
            if not doc:
                continue
            tf = Counter(doc); dl = len(doc); score = 0.0
            for term, q_count in qtf.items():
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = math.log(1.0 + (self.n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5))
                score += idf * (f * 2.0 / (f + 1.2 * (0.25 + 0.75 * dl / max(self.avgdl, 1e-6))))
            if score > 0:
                scored.append((score, node_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [node_id for _, node_id in scored[:top_k]]


def prompt_instruction(dataset: str, label_options=None) -> str:
    if dataset == "fever":
        return "Classify the claim using only the evidence. Return exactly one label: SUPPORTS, REFUTES, or NOT ENOUGH INFO."
    if dataset == "multifc":
        if not label_options:
            raise ValueError("MultiFC requires the training labels for the claim's source")
        return "Classify the claim using only the evidence. Return exactly one label from: " + "; ".join(label_options) + "."
    if dataset in {"2wikimultihopqa", "hotpotqa", "iirc", "multihoprag", "musique"}:
        return "Answer the multi-hop question using only the evidence. Compose the necessary facts and return only a concise final answer. If the evidence is insufficient, say INSUFFICIENT EVIDENCE."
    if dataset in {"locomo", "longmemeval"}:
        return "Answer the memory question using only the supplied memory evidence. Return a concise answer; if the memory is insufficient, say INSUFFICIENT EVIDENCE."
    return "Answer the question using only the evidence. If the evidence is insufficient, say INSUFFICIENT EVIDENCE. Return only the answer."


def record_memory_ids(dataset: str, bundle, record):
    """Recover per-query snapshots for conversation-memory datasets."""
    global_ids = set(bundle.metadata.get("memory_node_ids", []))
    if global_ids:
        return global_ids
    if dataset == "locomo":
        scene = str(record.metadata.get("scene_id", "")); prefix = int(record.metadata.get("prefix_session", 15))
        return {nid for nid, node in bundle.nodes.items() if str(nid).startswith(scene + "::") and (node.get("node_kind") == "scene_root" or int(node.get("session_position", -1)) <= prefix)}
    if dataset == "longmemeval":
        base = str(record.record_id).split("::", 1)[0]
        first = record.metadata.get("first_evidence_session_position")
        last = record.metadata.get("last_evidence_session_position")
        is_post = str(record.metadata.get("snapshot", "")).startswith("post")
        cutoff = last if is_post else first
        if cutoff is None:
            raise ValueError(f"Missing per-query LongMemEval cutoff: {record.record_id}")
        return {
            nid for nid, node in bundle.nodes.items()
            if str(nid).startswith(base + "::")
            and not node.get("evaluation_only", False)
            and (
                int(node.get("session_position", -1)) <= int(cutoff)
                if is_post else int(node.get("session_position", -1)) < int(cutoff)
            )
        }
    raise ValueError(f"Dataset {dataset} has no memory_node_ids and no snapshot adapter")


class QwenGenerator:
    def __init__(self, model_path: str, max_new_tokens: int, max_input_tokens: int, quantize_4bit: bool = False):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            **({"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)} if quantize_4bit else {}),
            # The 3090 has enough memory for Qwen3-8B in bf16.  Force the
            # complete model onto CUDA so a silent CPU offload cannot turn the
            # downstream run into an hours-long fallback path.
            device_map={"": 0},
            local_files_only=True,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens

    def _encode(self, prompt: str):
        raw = self.tokenizer(prompt, truncation=False, return_tensors="pt")
        n = int(raw["input_ids"].shape[1])
        if n > self.max_input_tokens:
            raise RuntimeError(
                f"Input prompt has {n} tokens, exceeding --max-input-tokens="
                f"{self.max_input_tokens}; refusing silent truncation"
            )
        return raw.to(self.model.device)

    def answer(self, question: str, docs: list[str], dataset: str = "", label_options=None) -> str:
        evidence = "\n".join(f"[{i + 1}] {text}" for i, text in enumerate(docs))
        instruction = prompt_instruction(dataset, label_options) + "\n\n"
        messages = [{
            "role": "user",
            "content": instruction + f"Question: {question}\nEvidence:\n{evidence}",
        }]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self._encode(prompt)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def answer_with_scores(self, prompt: str, max_new_tokens: int):
        inputs = self._encode(prompt)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )
        generated = output.sequences[0, inputs["input_ids"].shape[1] :]
        probs = []
        for step, logits in enumerate(output.scores):
            if step >= len(generated):
                break
            probs.append(float(torch.softmax(logits[0], dim=-1)[generated[step]].item()))
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip(), probs


class AdaptiveJudger:
    """FlashRAG's official Adaptive-RAG A/B/C classifier control flow."""
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True)
        self.model.eval()

    def judge(self, question: str) -> str:
        batch = self.tokenizer([question], truncation=True, padding=True, max_length=512, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            scores = self.model.generate(**batch, return_dict_in_generate=True, output_scores=True, max_length=8).scores[0]
        ids = [self.tokenizer("A").input_ids[0], self.tokenizer("B").input_ids[0], self.tokenizer("C").input_ids[0]]
        probs = torch.softmax(torch.stack([scores[:, i] for i in ids]), dim=0)
        label = ["A", "B", "C"][int(torch.argmax(probs[:, 0]).item())]
        decoded = self.tokenizer.decode(self.model.generate(**batch, max_length=8)[0], skip_special_tokens=True).strip()
        if decoded and decoded[0] not in {"A", "B", "C"}:
            raise RuntimeError(f"Adaptive classifier did not emit A/B/C (decoded={decoded!r})")
        return label


def load_garden_scores(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing fixed GARDEN score file: {path}")
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["query_id"])
            if key in rows:
                raise ValueError(f"Duplicate GARDEN score row: {key}")
            rows[key] = float(row["score"])
    return rows


def load_thresholds(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing fixed operating thresholds: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            dataset = row["dataset"]
            if dataset in rows:
                raise ValueError(f"Duplicate threshold row: {dataset}")
            rows[dataset] = float(row["threshold"])
        return rows


def run(args):
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    unknown = sorted(set(methods) - METHODS)
    if unknown:
        raise NotImplementedError(f"Official baseline adapters not wired yet: {unknown}")
    score_path = Path(args.garden_scores)
    threshold_path = Path(args.garden_thresholds)
    garden_scores = load_garden_scores(score_path) if "garden" in methods else {}
    thresholds = load_thresholds(threshold_path) if "garden" in methods else {}
    generator = QwenGenerator(args.model_path, args.max_new_tokens, args.max_input_tokens, args.quantize_4bit)
    judger = AdaptiveJudger(args.adaptive_model_path) if "adaptive-rag" in methods else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = []
    excluded = set()
    if args.exclude_details:
        with Path(args.exclude_details).open(encoding="utf-8", newline="") as f:
            excluded = {(r["dataset"], r["method"], r["query_id"]) for r in csv.DictReader(f)}
    if args.checkpoint_path and Path(args.checkpoint_path).exists():
        raise FileExistsError("Checkpoint already exists; use a new path to avoid duplicate rows")
    for dataset in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        bundle = load_extension_bundle(dataset, seed=args.seed, memory_fraction=args.memory_fraction)
        split = args.split
        split_ids = bundle.metadata["split_record_ids"][split]
        source_labels = {}
        if dataset == "multifc":
            reference = ROOT / "data/raw/MultiFC/codalab/reference_multi_fc.zip"
            with zipfile.ZipFile(reference) as archive:
                released_labels = set(archive.read("labels.txt").decode("utf-8").splitlines())
            for index in bundle.metadata["split_indices"]["train"]:
                train_record = bundle.records[index]
                source = train_record.record_id.split("-", 1)[0]
                label = str(train_record.metadata["multifc_label"]).strip()
                if label in released_labels:
                    source_labels.setdefault(source, set()).add(label)
        # Rank the full split once; when --skip-overlimit is enabled, consume
        # the next deterministic record until exactly sample-size valid rows
        # are produced rather than silently returning fewer than requested.
        records = deterministic_sample(bundle.records, split_ids, 10**12, args.seed)
        memory = record_memory_ids(dataset, bundle, records[0]) if records else set()
        all_nodes = set(bundle.nodes)
        inverted = build_inverted(bundle.nodes)
        bm25 = BM25Index(bundle.nodes)
        neighbors = {}
        if "graphrag" in methods:
            for edge in bundle.edges:
                neighbors.setdefault(edge.source, set()).add(edge.target)
                neighbors.setdefault(edge.target, set()).add(edge.source)
        for method in methods:
            processed = 0
            for pos, record in enumerate(records, 1):
                if processed >= args.sample_size:
                    break
                if (dataset, method, record.record_id) in excluded:
                    continue
                memory = record_memory_ids(dataset, bundle, record)
                label_options = sorted(source_labels[record.record_id.split("-", 1)[0]]) if dataset == "multifc" else None
                started = time.perf_counter()
                if method in {"memory-rag", "garden", "flare"}:
                    base_ids = bm25.rank(record.query, memory, args.top_k)
                else:
                    base_ids = []
                triggered = False
                flare_triggered = False
                garden_memory_anchor_preserved = 0
                if method == "graphrag":
                    # Transparent GraphRAG-local baseline: memory anchors
                    # followed by one-hop expansion inside the current graph.
                    # This is not the full LLM-indexed GraphRAG stack.
                    anchors = bm25.rank(record.query, memory, max(2, args.top_k // 2))
                    expanded = set(anchors)
                    for anchor in anchors:
                        expanded.update(neighbors.get(anchor, set()) & memory)
                    doc_ids = bm25.rank(record.query, expanded, args.top_k)
                    score = None
                elif method == "garden":
                    score = garden_scores.get((dataset, record.record_id))
                    if score is None:
                        raise KeyError(f"Missing GARDEN score for {dataset}/{record.record_id}")
                    triggered = score >= thresholds[dataset]
                    if triggered:
                        acquired = bm25.rank(record.query, all_nodes - memory, args.top_k)
                        # Evidence-preserving acquisition: keep the best
                        # memory anchor, then rerank the remaining union.
                        # This prevents an OOD route from discarding useful
                        # in-memory evidence solely because acquired nodes
                        # were prepended before the fixed top-k truncation.
                        union_ids = set(acquired) | set(base_ids)
                        reranked = bm25.rank(record.query, union_ids, args.top_k)
                        anchor = base_ids[:1]
                        doc_ids = list(dict.fromkeys(anchor + reranked))[: args.top_k]
                        garden_memory_anchor_preserved = int(bool(anchor))
                    else:
                        doc_ids = base_ids
                else:
                    score = None
                    doc_ids = base_ids
                if len(doc_ids) > args.top_k or len(doc_ids) != len(set(doc_ids)):
                    raise RuntimeError(f"Invalid retrieval list for {dataset}/{method}/{record.record_id}: {doc_ids}")
                docs = [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in doc_ids]
                try:
                    if method == "flare":
                        # Official FLARE control flow: short look-ahead generation,
                        # token-confidence trigger, then retrieval and regeneration.
                        evidence = "\n".join(f"[{i + 1}] {text}" for i, text in enumerate(docs))
                        flare_instruction = prompt_instruction(dataset, label_options)
                        prompt = generator.tokenizer.apply_chat_template([{"role": "user", "content": f"{flare_instruction} Question: {record.query}\nEvidence:\n{evidence}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        lookahead, probs = generator.answer_with_scores(prompt, min(64, args.max_new_tokens))
                        if probs and min(probs) < args.flare_threshold:
                            flare_triggered = True
                            extra_ids = bm25.rank(record.query + " " + lookahead, all_nodes - memory, args.top_k)
                            # Triggered FLARE retrieval must be able to replace the
                            # initial evidence; appending after a full top-k list
                            # and truncating would silently reduce FLARE to RAG.
                            doc_ids = list(dict.fromkeys(extra_ids + doc_ids))[: args.top_k]
                            docs = [str(bundle.nodes[node_id].get("text", bundle.nodes[node_id].get("title", ""))) for node_id in doc_ids]
                        answer = generator.answer(record.query, docs, dataset, label_options)
                    else:
                        answer = generator.answer(record.query, docs, dataset, label_options)
                except RuntimeError as exc:
                    if args.skip_overlimit and "exceeding --max-input-tokens" in str(exc):
                        print(f"[SKIP_OVERLIMIT] dataset={dataset} method={method} query_id={record.record_id}", flush=True)
                        continue
                    raise
                elapsed = time.perf_counter() - started
                gold = str(record.metadata.get("fever_label", record.metadata.get("multifc_label", record.metadata.get("answer", ""))))
                metric_answer = canonical_answer(dataset, answer)
                detail.append({
                    "dataset": dataset,
                    "split": split,
                    "query_id": record.record_id,
                    "method": method,
                    "label": record.label.value,
                    "question": record.query,
                    "gold_answer": gold,
                    "answer": answer,
                    "retrieved_node_ids": json.dumps(doc_ids),
                    "gold_evidence_recall": len(set(doc_ids) & set(record.gold_evidence_ids)) / max(len(record.gold_evidence_ids), 1),
                    "retrieval_supported": int(bool(set(doc_ids) & set(record.gold_evidence_ids))),
                    "garden_score": score,
                    "garden_triggered": int(triggered),
                    "garden_memory_anchor_preserved": garden_memory_anchor_preserved,
                    "flare_triggered": int(flare_triggered),
                    "em": int(norm(metric_answer) == norm(gold) and bool(gold)),
                    "f1": f1_score(metric_answer, gold) if gold else "",
                    "latency_sec": elapsed,
                })
                if args.checkpoint_path:
                    checkpoint = Path(args.checkpoint_path)
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    needs_header = not checkpoint.exists() or checkpoint.stat().st_size == 0
                    with checkpoint.open("a", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(detail[-1]))
                        if needs_header:
                            writer.writeheader()
                        writer.writerow(detail[-1])
                processed += 1
                if processed == 1 or processed % 10 == 0 or processed == args.sample_size:
                    print(f"{dataset}/{method}: {processed}/{args.sample_size} (ranked={pos})", flush=True)
            if processed < args.sample_size:
                raise RuntimeError(f"Only {processed}/{args.sample_size} eligible rows for {dataset}/{method}")
            dataset_rows = [r for r in detail if r["dataset"] == dataset and r["method"] == method]
            print(
                "[RESULT] "
                f"dataset={dataset} method={method} n={len(dataset_rows)} "
                f"em={np.mean([r['em'] for r in dataset_rows]):.6f} "
                f"f1={np.mean([float(r['f1']) if r['f1'] != '' else 0.0 for r in dataset_rows]):.6f} "
                f"evidence_recall={np.mean([r['gold_evidence_recall'] for r in dataset_rows]):.6f} "
                f"supported={np.mean([r['retrieval_supported'] for r in dataset_rows]):.6f} "
                f"latency={np.mean([r['latency_sec'] for r in dataset_rows]):.4f}",
                flush=True,
            )
    stem = out_dir / f"garden_llm_downstream_{args.output_tag}"
    detail_jsonl = stem.with_name(stem.name + "_details.jsonl")
    detail_csv = stem.with_name(stem.name + "_details.csv")
    summary_csv = stem.with_name(stem.name + "_summary.csv")
    with detail_jsonl.open("w", encoding="utf-8") as handle:
        for row in detail:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with detail_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader(); writer.writerows(detail)
    summary = []
    for key in sorted({(r["dataset"], r["method"]) for r in detail}):
        rows = [r for r in detail if (r["dataset"], r["method"]) == key]
        summary.append({"dataset": key[0], "method": key[1], "n": len(rows), "em": np.mean([r["em"] for r in rows]), "f1": np.mean([float(r["f1"]) if r["f1"] != "" else 0.0 for r in rows]), "evidence_recall": np.mean([r["gold_evidence_recall"] for r in rows]), "retrieval_supported": np.mean([r["retrieval_supported"] for r in rows]), "mean_latency_sec": np.mean([r["latency_sec"] for r in rows])})
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    stem.with_suffix(".json").write_text(json.dumps({"config": vars(args), "methods": methods}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", required=True)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--skip-overlimit", action="store_true")
    parser.set_defaults(skip_overlimit=True)
    parser.add_argument("--methods", default="memory-rag,garden")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--quantize-4bit", action="store_true", help="load the generator with 4-bit weights")
    parser.add_argument("--garden-scores", default="")
    parser.add_argument("--garden-thresholds", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--exclude-details", default="", help="skip queries already generated for each method")
    parser.add_argument("--checkpoint-path", default="", help="append each completed row to this CSV")
    parser.add_argument("--output-tag", required=True)
    parser.add_argument("--flare-threshold", type=float, default=0.2)
    parser.add_argument("--adaptive-model-path", default="")
    run(parser.parse_args())
