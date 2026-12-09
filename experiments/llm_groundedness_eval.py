"""Fixed Qwen judge for downstream groundedness and abstention metrics."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from garden_dataset_adapters import load_extension_bundle


LABEL_RE = re.compile(r"\b(GROUNDED_YES|GROUNDED_NO|GROUNDED_ABSTAIN|ABSTAIN)\b.*?\b(RELEVANT_YES|RELEVANT_NO)\b", re.I | re.S)


class Judge:
    def __init__(self, model_path: str, max_input_tokens: int, quantize_4bit: bool = False):
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True, **({"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)} if quantize_4bit else {}))
        self.model.eval(); self.max_input_tokens = max_input_tokens

    def score(self, question: str, answer: str, evidence: list[str]):
        docs = "\n".join(f"[{i + 1}] {x}" for i, x in enumerate(evidence))
        content = (
            "You are a strict evidence-groundedness evaluator. Return ONLY two labels in this exact order: "
            "GROUNDED_YES or GROUNDED_NO or ABSTAIN, followed by RELEVANT_YES or RELEVANT_NO. "
            "grounded=yes only when every factual claim in the answer is supported by the evidence; "
            "grounded=abstain when the answer explicitly says the evidence is insufficient and makes no unsupported claim; "
            "grounded=no otherwise. relevant=yes only when the answer addresses the question.\n\n"
            f"Question: {question}\nAnswer: {answer}\nEvidence:\n{docs}"
        )
        prompt = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        raw = self.tok(prompt, truncation=False, return_tensors="pt")
        n = int(raw["input_ids"].shape[1])
        if n > self.max_input_tokens:
            return None
        raw = raw.to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**raw, max_new_tokens=12, do_sample=False)
        text = self.tok.decode(out[0][raw["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = LABEL_RE.search(text)
        if not m:
            raise RuntimeError(f"Judge emitted invalid JSON: {text!r}")
        grounded = {"grounded_yes": "yes", "grounded_no": "no", "grounded_abstain": "abstain", "abstain": "abstain"}[m.group(1).lower()]
        relevant = "yes" if m.group(2).lower() == "relevant_yes" else "no"
        return grounded, relevant


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--details", nargs="+", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--quantize-4bit", action="store_true", help="load the judge with 4-bit weights")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-input-tokens", type=int, default=16384)
    p.add_argument("--skip-overlimit", action="store_true", help="skip judge prompts exceeding the fixed input limit")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    judge = Judge(args.model_path, args.max_input_tokens, args.quantize_4bit)
    rows_out = []
    skipped = 0
    bundles = {}
    for detail_path in args.details:
        rows = list(csv.DictReader(Path(detail_path).open(encoding="utf-8", newline="")))
        for pos, row in enumerate(rows, 1):
            d = row["dataset"]
            if d not in bundles:
                bundles[d] = load_extension_bundle(d, seed=13, memory_fraction=0.65)
            bundle = bundles[d]
            ids = json.loads(row["retrieved_node_ids"])
            evidence = [str(bundle.nodes[i].get("text", bundle.nodes[i].get("title", ""))) for i in ids]
            scored = judge.score(row["question"], row["answer"], evidence)
            if scored is None:
                if not args.skip_overlimit:
                    raise RuntimeError("Judge prompt exceeds max_input_tokens; rerun with --skip-overlimit")
                skipped += 1
                print(f"[JUDGE_SKIP_OVERLIMIT] {Path(detail_path).name}: {pos}/{len(rows)}", flush=True)
                continue
            grounded, relevant = scored
            label = row.get("label", "")
            rows_out.append({"dataset": d, "method": row["method"], "query_id": row["query_id"], "label": label, "grounded": grounded, "relevant": relevant, "em": row["em"], "f1": row["f1"], "evidence_recall": row["gold_evidence_recall"], "garden_triggered": row.get("garden_triggered", ""), "flare_triggered": row.get("flare_triggered", "")})
            if pos == len(rows) or pos % 20 == 0:
                print(f"judge {Path(detail_path).name}: {pos}/{len(rows)}", flush=True)
    if not rows_out:
        raise RuntimeError("No judgeable rows remain after input-length filtering")
    detail_out = out / "rq8_groundedness_details.csv"
    with detail_out.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
    summary = []
    for key in sorted({(r["dataset"], r["method"]) for r in rows_out}):
        rs = [r for r in rows_out if (r["dataset"], r["method"]) == key]
        ood = [r for r in rs if "ood" in r["label"].lower()]
        safe = [r for r in rs if r["grounded"] in {"yes", "abstain"}]
        ood_safe = [r for r in ood if r["grounded"] in {"yes", "abstain"}]
        summary.append({"dataset": key[0], "method": key[1], "n": len(rs), "skipped_overlimit": skipped, "grounded_rate": np.mean([r["grounded"] == "yes" for r in rs]), "abstain_rate": np.mean([r["grounded"] == "abstain" for r in rs]), "unsupported_rate": np.mean([r["grounded"] == "no" for r in rs]), "relevant_rate": np.mean([r["relevant"] == "yes" for r in rs]), "safe_rate": len(safe) / max(len(rs), 1), "ood_n": len(ood), "ood_safe_rate": len(ood_safe) / max(len(ood), 1), "trigger_rate": np.mean([float(r["garden_triggered"]) if r["garden_triggered"] != "" else 0.0 for r in rs]), "flare_trigger_rate": np.mean([float(r["flare_triggered"]) if r["flare_triggered"] != "" else 0.0 for r in rs])})
        print(f"[JUDGE_RESULT] dataset={key[0]} method={key[1]} n={len(rs)} grounded={summary[-1]['grounded_rate']:.4f} abstain={summary[-1]['abstain_rate']:.4f} unsupported={summary[-1]['unsupported_rate']:.4f} ood_safe={summary[-1]['ood_safe_rate']:.4f}", flush=True)
    with (out / "rq8_groundedness_summary.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)


if __name__ == "__main__":
    main()
