"""Fit the semantic-safe residual PF-GARDEN on exported C++ features."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_metrics import detection_metrics


ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "results" / "cpp-features"
OUT_DIR = ROOT / "results"
BASE_INDICES = tuple(range(14))
ROUTED_V1_INDICES = tuple(range(19))
GRAPH_V2_INDICES = tuple(range(19, 33))


def load_rows(name: str, args: argparse.Namespace) -> dict[str, np.ndarray]:
    bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
    train_ids = {bundle.records[index].record_id for index in bundle.metadata["split_indices"]["train"]}
    eval_split = getattr(args, "eval_split", "validation")
    validation_ids = {bundle.records[index].record_id for index in bundle.metadata["split_indices"][eval_split]}
    source = FEATURE_DIR / f"garden_features_{name}_seed{args.seed}{args.feature_variant}_reliability-features.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing reliability-features C++ output: {source}")
    by_id = {record.record_id: record for record in bundle.records}
    values = {"features": [], "labels": [], "splits": [], "query_ids": [], "groups": []}
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["architecture"] != args.architecture or row["policy"] != args.policy:
                continue
            query_id = row["query_id"]
            if query_id in train_ids:
                split = "train"
            elif query_id in validation_ids:
                split = eval_split
            else:
                raise ValueError(f"Unexpected query outside train/validation: {name}/{query_id}")
            values["features"].append([float(row[f"f{index}"]) for index in range(33)])
            values["labels"].append(0 if int(row["label"]) == 0 else 1)
            values["splits"].append(split)
            values["query_ids"].append(query_id)
            record = by_id[query_id]
            values["groups"].append(
                str(record.metadata["scene_id"]) if name == "locomo" else query_id
            )
    return {
        "features": np.asarray(values["features"], dtype=np.float64),
        "labels": np.asarray(values["labels"], dtype=np.int64),
        "splits": np.asarray(values["splits"], dtype=object),
        "query_ids": np.asarray(values["query_ids"], dtype=object),
        "groups": np.asarray(values["groups"], dtype=object),
    }


def balanced_lr() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)


def clipped_logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return np.log(probability / (1.0 - probability))


def reliability(features: np.ndarray) -> np.ndarray:
    family_coverage = np.clip(features[:, 21], 0.0, 1.0)
    reachable_anchor_fraction = np.clip(features[:, 22], 0.0, 1.0)
    support_confidence = np.clip(features[:, 28], 0.0, 1.0)
    local_consistency = 1.0 - np.clip(features[:, 29], 0.0, 1.0)
    policy_certainty = 1.0 - np.clip(features[:, 27], 0.0, 1.0)
    return family_coverage * reachable_anchor_fraction * support_confidence * local_consistency * policy_certainty


def fit_offset_logistic(
    graph_features: np.ndarray,
    labels: np.ndarray,
    base_logit: np.ndarray,
    reliability_score: np.ndarray,
) -> np.ndarray:
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    sample_weight = len(labels) / (2.0 * counts[labels])
    design = np.column_stack((np.ones(len(graph_features)), graph_features))

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        logits = base_logit + reliability_score * (design @ parameters)
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        loss = np.sum(sample_weight * (np.logaddexp(0.0, logits) - labels * logits)) / np.sum(sample_weight)
        loss += 0.5 * np.sum(parameters[1:] ** 2) / len(labels)
        residual = sample_weight * (probabilities - labels) * reliability_score / np.sum(sample_weight)
        gradient = design.T @ residual
        gradient[1:] += parameters[1:] / len(labels)
        return float(loss), gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Residual offset optimization failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def metric_row(name: str, method: str, labels: np.ndarray, scores: np.ndarray, train_n: int) -> dict[str, object]:
    return {
        "dataset": name,
        "method": method,
        "split": "validation",
        "n": len(labels),
        "train_n": train_n,
        "label_counts": json.dumps(dict(Counter("id" if value == 0 else "ood" for value in labels)), sort_keys=True),
        **detection_metrics(labels, scores),
    }


def run(args: argparse.Namespace) -> None:
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    results = []
    score_rows = []
    for name in names:
        print(f"semantic-safe residual {name}", flush=True)
        item = load_rows(name, args)
        train = item["splits"] == "train"
        validation = item["splits"] == "validation"
        train_x, train_y = item["features"][train], item["labels"][train]
        validation_x, validation_y = item["features"][validation], item["labels"][validation]

        base_scaler = StandardScaler().fit(train_x[:, BASE_INDICES])
        base_train_scaled = base_scaler.transform(train_x[:, BASE_INDICES])
        base_validation_scaled = base_scaler.transform(validation_x[:, BASE_INDICES])
        if name == "locomo":
            train_groups = item["groups"][train]
            folds = StratifiedGroupKFold(
                n_splits=min(5, len(np.unique(train_groups))), shuffle=True, random_state=args.seed
            )
            cv_groups = train_groups
        else:
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
            cv_groups = None
        base_oof = cross_val_predict(
            balanced_lr(), base_train_scaled, train_y, cv=folds, groups=cv_groups, method="predict_proba"
        )[:, 1]
        base_model = balanced_lr().fit(base_train_scaled, train_y)
        base_validation = base_model.predict_proba(base_validation_scaled)[:, 1]

        graph_scaler = StandardScaler().fit(train_x[:, GRAPH_V2_INDICES])
        graph_train = graph_scaler.transform(train_x[:, GRAPH_V2_INDICES])
        graph_validation = graph_scaler.transform(validation_x[:, GRAPH_V2_INDICES])
        parameters = fit_offset_logistic(
            graph_train,
            train_y,
            clipped_logit(base_oof),
            reliability(train_x),
        )
        validation_design = np.column_stack((np.ones(len(graph_validation)), graph_validation))
        residual_logit = clipped_logit(base_validation) + reliability(validation_x) * (validation_design @ parameters)
        residual_scores = 1.0 / (1.0 + np.exp(-np.clip(residual_logit, -40.0, 40.0)))

        routed_scaler = StandardScaler().fit(train_x[:, ROUTED_V1_INDICES])
        routed_model = balanced_lr().fit(routed_scaler.transform(train_x[:, ROUTED_V1_INDICES]), train_y)
        routed_scores = routed_model.predict_proba(routed_scaler.transform(validation_x[:, ROUTED_V1_INDICES]))[:, 1]
        full_indices = tuple(range(33))
        full_scaler = StandardScaler().fit(train_x[:, full_indices])
        full_model = balanced_lr().fit(full_scaler.transform(train_x[:, full_indices]), train_y)
        full_scores = full_model.predict_proba(full_scaler.transform(validation_x[:, full_indices]))[:, 1]

        methods = {
            "legacy-memory14": base_validation,
            "pf-shared-v1-features": routed_scores,
            "pf-shared-v2-single-lr": full_scores,
            "semantic-safe-residual-pf": residual_scores,
        }
        for method, scores in methods.items():
            results.append(metric_row(name, method, validation_y, scores, len(train_y)))
        reliability_values = reliability(validation_x)
        for query_id, label, base_score, residual_score, gate in zip(
            item["query_ids"][validation], validation_y, base_validation, residual_scores, reliability_values
        ):
            score_rows.append({
                "dataset": name,
                "query_id": query_id,
                "label": int(label),
                "base_score": float(base_score),
                "residual_score": float(residual_score),
                "graph_reliability": float(gate),
            })

    suffix = f"_{args.output_tag}" if args.output_tag else ""
    output = OUT_DIR / f"garden_semantic_safe_residual_{'-'.join(names)}{suffix}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    scores_output = output.with_name(output.stem + "_scores.csv")
    with scores_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader(); writer.writerows(score_rows)
    output.with_suffix(".json").write_text(json.dumps({
        "datasets": names,
        "split": "train+validation",
        "base": "balanced LR on legacy memory-14",
        "residual": "L2-regularized logistic offset on v2 graph features",
        "base_train_prediction": "5-fold out-of-fold",
        "reliability": "family_coverage * reachable_anchor_fraction * mean_support_confidence * local_consistency * policy_certainty",
        "validation_or_test_training": False,
        "output": str(output.relative_to(ROOT)),
        "scores": str(scores_output.relative_to(ROOT)),
    }, indent=2), encoding="utf-8")
    print(f"wrote {output} rows={len(results)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="locomo,iirc")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--feature-variant", default="")
    parser.add_argument("--architecture", choices=["af-garden", "pf-garden"], default="pf-garden")
    parser.add_argument("--policy", choices=["fixed", "shared"], default="shared")
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    run(parser.parse_args())
