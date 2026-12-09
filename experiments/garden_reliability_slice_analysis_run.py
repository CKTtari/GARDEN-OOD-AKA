"""Slice the unified GARDEN detector using protocol support labels.

The input is a query-level score artifact produced by
``garden_reliability_gated_detector_run.py``.  Support labels and joint-OOD
flags are read from the dataset bundles; no labels or missing slices are
synthesized.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_metrics import detection_metrics


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
METHOD_COLUMNS = {
    "semantic-anchor": "semantic_anchor_score",
    "semantic-density-backbone": "backbone_score",
    "garden-without-reliability-gate": "ungated_garden_score",
    "reliability-gated-garden": "score",
}


def slice_masks(labels: np.ndarray, joint: np.ndarray, reliability: np.ndarray, guard: np.ndarray):
    yield "support-label", "overall", np.ones(len(labels), dtype=bool)
    yield "support-label", "coverage_ood", np.isin(labels, ("id", "coverage_ood"))
    yield "support-label", "structural_ood", np.isin(labels, ("id", "structural_ood"))
    yield "support-label", "joint_ood", (labels == "id") | joint
    yield "graph-reliability", "zero", reliability == 0.0
    yield "graph-reliability", "low_nonzero_(0,0.25]", (reliability > 0.0) & (reliability <= 0.25)
    yield "graph-reliability", "medium_(0.25,0.5]", (reliability > 0.25) & (reliability <= 0.5)
    yield "graph-reliability", "high_(0.5,1]", reliability > 0.5
    yield "support-density-guard", "low_[0,0.2]", guard <= 0.2
    yield "support-density-guard", "medium_(0.2,0.35]", (guard > 0.2) & (guard <= 0.35)
    yield "support-density-guard", "high_(0.35,0.5)", guard > 0.35


def run(args: argparse.Namespace) -> None:
    score_path = Path(args.scores).resolve()
    if not score_path.is_file():
        raise FileNotFoundError(f"Missing query-level score artifact: {score_path}")
    names = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    with score_path.open("r", encoding="utf-8", newline="") as handle:
        score_rows = list(csv.DictReader(handle))
    required = {"dataset", "query_id", "label", "graph_reliability", "semantic_guard_weight", *METHOD_COLUMNS.values()}
    missing = sorted(required - set(score_rows[0]))
    if missing:
        raise ValueError(f"Score artifact is missing required fields: {missing}")

    output_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    for name in names:
        print(f"slice analysis {name}: loading labels", flush=True)
        dataset_rows = [row for row in score_rows if row["dataset"] == name]
        bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
        validation_records = {
            bundle.records[index].record_id: bundle.records[index]
            for index in bundle.metadata["split_indices"]["validation"]
        }
        score_ids = [row["query_id"] for row in dataset_rows]
        if len(score_ids) != len(set(score_ids)) or set(score_ids) != set(validation_records):
            raise ValueError(
                f"Validation query mismatch for {name}: scores={len(score_ids)} "
                f"unique={len(set(score_ids))} protocol={len(validation_records)}"
            )

        support_labels = np.asarray([validation_records[qid].label.value for qid in score_ids], dtype=object)
        joint = np.asarray([validation_records[qid].joint_ood for qid in score_ids], dtype=bool)
        binary = np.asarray([0 if label == "id" else 1 for label in support_labels], dtype=np.int64)
        stored_binary = np.asarray([int(row["label"]) for row in dataset_rows], dtype=np.int64)
        if not np.array_equal(binary, stored_binary):
            raise ValueError(f"Stored binary labels disagree with protocol support labels for {name}")
        reliability = np.asarray([float(row["graph_reliability"]) for row in dataset_rows])
        guard = np.asarray([float(row["semantic_guard_weight"]) for row in dataset_rows])
        scores = {
            method: np.asarray([float(row[column]) for row in dataset_rows])
            for method, column in METHOD_COLUMNS.items()
        }

        for row, label, is_joint in zip(dataset_rows, support_labels, joint):
            annotation_rows.append(
                {
                    "dataset": name,
                    "query_id": row["query_id"],
                    "support_label": label,
                    "joint_ood": int(is_joint),
                    "graph_reliability": row["graph_reliability"],
                    "semantic_guard_weight": row["semantic_guard_weight"],
                }
            )

        for family, slice_name, mask in slice_masks(support_labels, joint, reliability, guard):
            slice_y = binary[mask]
            counts = Counter("id" if value == 0 else "ood" for value in slice_y)
            available = len(counts) == 2
            for method, method_scores in scores.items():
                row: dict[str, object] = {
                    "dataset": name,
                    "split": "validation",
                    "slice_family": family,
                    "slice": slice_name,
                    "method": method,
                    "n": int(mask.sum()),
                    "label_counts": json.dumps(dict(counts), sort_keys=True),
                    "status": "ok" if available else "N/A: slice lacks both ID and OOD records",
                    "auroc": "",
                    "aupr": "",
                    "fpr95": "",
                    "ece": "",
                }
                if available:
                    row.update(detection_metrics(slice_y, method_scores[mask]))
                output_rows.append(row)
        print(f"  validation={len(binary)} labels={dict(Counter(support_labels))}", flush=True)

    tag = "-".join(names)
    output_tag = f"_{args.output_tag}" if args.output_tag else ""
    output = OUT_DIR / f"garden_reliability_slices_{tag}_seed{args.seed}{output_tag}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    annotation_output = output.with_name(output.stem + "_query_annotations.csv")
    with annotation_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(annotation_rows[0]))
        writer.writeheader()
        writer.writerows(annotation_rows)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "datasets": names,
                "split": "validation",
                "seed": args.seed,
                "memory_fraction": args.memory_fraction,
                "score_source": str(score_path.relative_to(ROOT)),
                "support_label_source": "dataset adapter ProtocolQuery",
                "synthetic_data": False,
                "output": str(output.relative_to(ROOT)),
                "query_annotations": str(annotation_output.relative_to(ROOT)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output} rows={len(output_rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument(
        "--datasets",
        default="2wikimultihopqa,fever,hotpotqa,iirc,locomo,longmemeval,multifc,multihoprag,musique",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--output-tag", default="")
    run(parser.parse_args())
