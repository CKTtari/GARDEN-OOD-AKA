"""Run the reliability-gated GARDEN detector on each dataset.

The detector has the same computation graph on every dataset:
1. a graph-feature backbone over MaxSim, normalized retrieval energy,
   train-ID query density, shrinkage Mahalanobis distance, and the historical
   memory-only dictionary;
2. one reliability-gated residual over the verified PF support features;
3. train-reference rank normalization (the residual-first deployed branch).
The support-density anchor blend is a separately reported diagnostic.

Only the train split fits parameters.  Dataset labels never select a detector
family or a feature subset, and validation/test scores do not alter the method.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_kb_geometry_baselines_run import kth_cosine_distance
from garden_metrics import detection_metrics
from garden_protocol_validation_run import encode
from garden_semantic_safe_residual_run import (
    GRAPH_V2_INDICES,
    balanced_lr,
    clipped_logit,
    fit_offset_logistic,
    load_rows,
    reliability,
)


ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAME = "validation"
OUT_DIR = ROOT / "results"
GEOMETRY_CACHE = OUT_DIR / "garden-query-geometry"
BASE_CHANNELS = (
    "maxsim",
    "retrieval-energy-normalized",
    "knn-id-query",
    "mahalanobis-shrinkage",
    "memory14",
)


def folds_for(name: str, labels: np.ndarray, groups: np.ndarray, seed: int):
    if name == "locomo":
        splitter = StratifiedGroupKFold(
            n_splits=min(5, len(np.unique(groups))), shuffle=True, random_state=seed
        )
        return list(splitter.split(np.zeros(len(labels)), labels, groups))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def rank_against(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(reference, dtype=np.float64))
    return np.searchsorted(ordered, values, side="right") / max(len(ordered), 1)


def orient_and_rank(
    train_values: np.ndarray, labels: np.ndarray, validation_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    positives = train_values[labels == 1]
    negatives = train_values[labels == 0]
    sign = 1.0 if float(np.mean(positives)) >= float(np.mean(negatives)) else -1.0
    oriented_train = sign * train_values
    oriented_validation = sign * validation_values
    return (
        rank_against(oriented_train, oriented_train),
        rank_against(oriented_train, oriented_validation),
        sign,
    )


def geometry_scores(
    name: str,
    query_ids: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
    model: SentenceTransformer,
) -> dict[str, np.ndarray]:
    GEOMETRY_CACHE.mkdir(parents=True, exist_ok=True)
    cache = GEOMETRY_CACHE / f"{name}_{args.model.replace('/', '-')}_seed{args.seed}_{args.eval_split}.npz"
    score_cache = cache.with_name(cache.stem + "_scores.npz")
    if score_cache.exists():
        saved_scores = np.load(score_cache, allow_pickle=False)
        if not np.array_equal(saved_scores["query_ids"].astype(str), query_ids.astype(str)):
            raise ValueError(f"Geometry score cache query order mismatch: {score_cache}")
        return {
            "train_knn": saved_scores["train_knn"],
            "validation_knn": saved_scores["validation_knn"],
            "train_mahalanobis": saved_scores["train_mahalanobis"],
            "validation_mahalanobis": saved_scores["validation_mahalanobis"],
        }
    bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
    text_by_id = {record.record_id: record.query for record in bundle.records}
    missing = sorted(set(query_ids) - set(text_by_id))
    if missing:
        raise ValueError(f"Missing real query texts for {name}: {missing[:3]}")
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        cached_ids = saved["query_ids"].astype(str)
        if not np.array_equal(cached_ids, query_ids.astype(str)):
            raise ValueError(f"Geometry cache query order mismatch: {cache}")
        embeddings = saved["embeddings"].astype(np.float32, copy=False)
    else:
        print(f"  encoding {len(query_ids)} real queries", flush=True)
        embeddings = encode(model, [text_by_id[str(query_id)] for query_id in query_ids], args.batch_size)
        np.savez_compressed(cache, query_ids=query_ids.astype(str), embeddings=embeddings)

    train_embeddings = embeddings[train_mask]
    validation_embeddings = embeddings[validation_mask]
    train_labels = labels[train_mask]
    train_knn = np.empty(len(train_embeddings), dtype=np.float64)
    train_mahalanobis = np.empty(len(train_embeddings), dtype=np.float64)
    for fit_indices, held_indices in folds:
        references = train_embeddings[fit_indices][train_labels[fit_indices] == 0]
        if len(references) < args.knn_k:
            raise ValueError(f"{name} fold has fewer than {args.knn_k} train-ID references")
        train_knn[held_indices] = kth_cosine_distance(
            train_embeddings[held_indices], references, args.knn_k
        )
        covariance = LedoitWolf().fit(references)
        centered = train_embeddings[held_indices] - covariance.location_
        train_mahalanobis[held_indices] = np.einsum(
            "ij,jk,ik->i", centered, covariance.precision_, centered
        )
    all_references = train_embeddings[train_labels == 0]
    validation_knn = kth_cosine_distance(validation_embeddings, all_references, args.knn_k)
    covariance = LedoitWolf().fit(all_references)
    centered = validation_embeddings - covariance.location_
    validation_mahalanobis = np.einsum(
        "ij,jk,ik->i", centered, covariance.precision_, centered
    )
    result = {
        "train_knn": train_knn,
        "validation_knn": validation_knn,
        "train_mahalanobis": train_mahalanobis,
        "validation_mahalanobis": validation_mahalanobis,
    }
    np.savez_compressed(score_cache, query_ids=query_ids.astype(str), **result)
    return result


def metric_row(
    dataset: str, method: str, labels: np.ndarray, scores: np.ndarray, train_n: int
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "method": method,
        "split": SPLIT_NAME,
        "n": len(labels),
        "train_n": train_n,
        "label_counts": json.dumps(
            dict(Counter("id" if value == 0 else "ood" for value in labels)), sort_keys=True
        ),
        **detection_metrics(labels, scores),
    }


def run(args: argparse.Namespace) -> None:
    global SPLIT_NAME
    SPLIT_NAME = args.eval_split
    if not 0.0 < args.train_id_quantile < 1.0:
        raise ValueError("--train-id-quantile must be strictly between 0 and 1")
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    model = SentenceTransformer(args.model, local_files_only=True)
    result_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    train_score_rows: list[dict[str, object]] = []
    operating_rows: list[dict[str, object]] = []
    configs: dict[str, object] = {}

    for name in names:
        print(f"reliability-gated GARDEN {name}", flush=True)
        item = load_rows(name, args)
        train_mask = item["splits"] == "train"
        validation_mask = item["splits"] == args.eval_split
        train_x = item["features"][train_mask]
        validation_x = item["features"][validation_mask]
        train_y = item["labels"][train_mask]
        validation_y = item["labels"][validation_mask]
        folds = folds_for(name, train_y, item["groups"][train_mask], args.seed)

        geometry = geometry_scores(
            name,
            item["query_ids"],
            train_mask,
            validation_mask,
            item["labels"],
            folds,
            args,
            model,
        )

        memory_model = make_pipeline(StandardScaler(), balanced_lr())
        fold_groups = item["groups"][train_mask] if name == "locomo" else None
        memory_oof = cross_val_predict(
            memory_model,
            train_x[:, :14],
            train_y,
            cv=folds,
            groups=fold_groups,
            method="predict_proba",
        )[:, 1]
        memory_validation = memory_model.fit(train_x[:, :14], train_y).predict_proba(
            validation_x[:, :14]
        )[:, 1]

        raw_channels = {
            "maxsim": (1.0 - train_x[:, 4], 1.0 - validation_x[:, 4]),
            "retrieval-energy-normalized": (train_x[:, 19], validation_x[:, 19]),
            "knn-id-query": (geometry["train_knn"], geometry["validation_knn"]),
            "mahalanobis-shrinkage": (
                geometry["train_mahalanobis"],
                geometry["validation_mahalanobis"],
            ),
            "memory14": (memory_oof, memory_validation),
        }
        ranked_train = []
        ranked_validation = []
        signs = {}
        for channel in BASE_CHANNELS:
            train_values, validation_values = raw_channels[channel]
            train_rank, validation_rank, sign = orient_and_rank(
                train_values, train_y, validation_values
            )
            ranked_train.append(train_rank)
            ranked_validation.append(validation_rank)
            signs[channel] = sign
        base_train_x = np.column_stack(ranked_train)
        base_validation_x = np.column_stack(ranked_validation)
        base_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=0,
                C=args.base_c,
            ),
        )
        base_oof = cross_val_predict(
            base_model, base_train_x, train_y, cv=folds, groups=fold_groups, method="predict_proba"
        )[:, 1]
        base_validation = base_model.fit(base_train_x, train_y).predict_proba(base_validation_x)[:, 1]

        def backbone_ablation(indices: tuple[int, ...]) -> np.ndarray:
            model_for_ablation = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=0,
                    C=args.base_c,
                ),
            )
            return model_for_ablation.fit(base_train_x[:, indices], train_y).predict_proba(
                base_validation_x[:, indices]
            )[:, 1]

        without_density = backbone_ablation((0, 1, 4))
        without_memory14 = backbone_ablation((0, 1, 2, 3))

        neighbor_train, neighbor_validation, neighbor_sign = orient_and_rank(
            train_x[:, 2], train_y, validation_x[:, 2]
        )
        semantic_anchor_train = ranked_train[0] + 0.75 * reliability(train_x) * (
            neighbor_train - ranked_train[0]
        )
        semantic_anchor_validation = ranked_validation[0] + 0.75 * reliability(validation_x) * (
            neighbor_validation - ranked_validation[0]
        )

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
        residual_logit = clipped_logit(base_validation) + reliability(validation_x) * (
            validation_design @ parameters
        )
        final_scores = 1.0 / (1.0 + np.exp(-np.clip(residual_logit, -40.0, 40.0)))
        train_design = np.column_stack((np.ones(len(graph_train)), graph_train))
        train_residual_logit = clipped_logit(base_oof) + reliability(train_x) * (
            train_design @ parameters
        )
        train_final_scores = 1.0 / (
            1.0 + np.exp(-np.clip(train_residual_logit, -40.0, 40.0))
        )
        final_rank_validation = rank_against(train_final_scores, final_scores)

        ungated_parameters = fit_offset_logistic(
            graph_train,
            train_y,
            clipped_logit(base_oof),
            np.ones(len(train_y), dtype=np.float64),
        )
        ungated_validation_logit = clipped_logit(base_validation) + (
            validation_design @ ungated_parameters
        )
        ungated_validation_scores = 1.0 / (
            1.0 + np.exp(-np.clip(ungated_validation_logit, -40.0, 40.0))
        )
        ungated_train_logit = clipped_logit(base_oof) + (train_design @ ungated_parameters)
        ungated_train_scores = 1.0 / (
            1.0 + np.exp(-np.clip(ungated_train_logit, -40.0, 40.0))
        )
        ungated_rank_validation = rank_against(ungated_train_scores, ungated_validation_scores)
        base_rank_validation = rank_against(base_oof, base_validation)
        support_to_candidate_ratio = np.exp(
            np.clip(validation_x[:, 32] - validation_x[:, 30], -30.0, 30.0)
        )
        semantic_guard_weight = 0.5 * support_to_candidate_ratio / (
            1.0 + support_to_candidate_ratio
        )
        train_support_to_candidate_ratio = np.exp(
            np.clip(train_x[:, 32] - train_x[:, 30], -30.0, 30.0)
        )
        train_semantic_guard_weight = 0.5 * train_support_to_candidate_ratio / (
            1.0 + train_support_to_candidate_ratio
        )
        hub_guarded_backbone = (
            semantic_guard_weight * semantic_anchor_validation
            + (1.0 - semantic_guard_weight) * base_rank_validation
        )
        if args.score_variant == "residual-first":
            # The reliability-gated residual is the deployed score.
            # The semantic/support blend remains an explicit diagnostic below.
            garden_scores = final_rank_validation
        else:
            garden_scores = (
                semantic_guard_weight * semantic_anchor_validation
                + (1.0 - semantic_guard_weight) * final_rank_validation
            )
        train_final_rank = rank_against(train_final_scores, train_final_scores)
        if args.score_variant == "residual-first":
            train_garden_scores = train_final_rank
        else:
            train_garden_scores = (
                train_semantic_guard_weight * semantic_anchor_train
                + (1.0 - train_semantic_guard_weight) * train_final_rank
            )
        ungated_blend_scores = (
            semantic_guard_weight * semantic_anchor_validation
            + (1.0 - semantic_guard_weight) * ungated_rank_validation
        )
        ungated_garden_scores = (
            ungated_rank_validation if args.score_variant == "residual-first" else ungated_blend_scores
        )

        ablations = {
            "maxsim-only": ranked_validation[0],
            "semantic-anchor": semantic_anchor_validation,
            "backbone-without-id-density": without_density,
            "backbone-without-memory14": without_memory14,
            "semantic-density-backbone": base_validation,
            "backbone-without-graph-residual": base_rank_validation,
            "reliability-gated-residual": final_scores,
            "hub-guarded-backbone-without-graph-residual": hub_guarded_backbone,
            "garden-without-reliability-gate": ungated_garden_scores,
            "reliability-gated-garden": garden_scores,
        }
        for method, scores in ablations.items():
            result_rows.append(metric_row(name, method, validation_y, scores, len(train_y)))
        for query_id, label, anchor_score, base_score, gate, final_score, final_rank, ungated_score, ungated_rank, hub_weight, garden_score, ungated_garden_score in zip(
            item["query_ids"][validation_mask],
            validation_y,
            semantic_anchor_validation,
            base_validation,
            reliability(validation_x),
            final_scores,
            final_rank_validation,
            ungated_validation_scores,
            ungated_rank_validation,
            semantic_guard_weight,
            garden_scores,
            ungated_garden_scores,
        ):
            score_rows.append(
                {
                    "dataset": name,
                    "query_id": query_id,
                    "label": int(label),
                    "semantic_anchor_score": float(anchor_score),
                    "backbone_score": float(base_score),
                    "graph_reliability": float(gate),
                    "residual_score": float(final_score),
                    "residual_rank": float(final_rank),
                    "ungated_residual_score": float(ungated_score),
                    "ungated_residual_rank": float(ungated_rank),
                    "semantic_guard_weight": float(hub_weight),
                    "score": float(garden_score),
                    "ungated_garden_score": float(ungated_garden_score),
                }
            )
        for query_id, label, garden_score in zip(
            item["query_ids"][train_mask], train_y, train_garden_scores
        ):
            train_score_rows.append(
                {
                    "dataset": name,
                    "query_id": query_id,
                    "label": int(label),
                    "score": float(garden_score),
                }
            )
        id_train_scores = train_garden_scores[train_y == 0]
        if len(id_train_scores) == 0:
            raise ValueError(f"No train ID scores available for operating threshold: {name}")
        threshold = float(np.quantile(id_train_scores, args.train_id_quantile))
        predictions = garden_scores >= threshold
        true_positive = int(np.sum(predictions & (validation_y == 1)))
        false_positive = int(np.sum(predictions & (validation_y == 0)))
        true_negative = int(np.sum(~predictions & (validation_y == 0)))
        false_negative = int(np.sum(~predictions & (validation_y == 1)))
        operating_rows.append(
            {
                "dataset": name,
                "split": args.eval_split,
                "threshold_source": "train-id-quantile",
                "train_id_quantile": args.train_id_quantile,
                "threshold": threshold,
                "n": len(validation_y),
                "tp": true_positive,
                "fp": false_positive,
                "tn": true_negative,
                "fn": false_negative,
                "tpr": true_positive / max(true_positive + false_negative, 1),
                "fpr": false_positive / max(false_positive + true_negative, 1),
                "accuracy": (true_positive + true_negative) / len(validation_y),
            }
        )
        configs[name] = {
            "channel_orientation": signs,
            "neighbor_orientation": neighbor_sign,
            "mean_graph_reliability_train": float(np.mean(reliability(train_x))),
            "mean_graph_reliability_validation": float(np.mean(reliability(validation_x))),
            "mean_semantic_guard_weight_validation": float(np.mean(semantic_guard_weight)),
            "graph_residual_parameter_norm": float(np.linalg.norm(parameters[1:])),
            "ungated_graph_residual_parameter_norm": float(np.linalg.norm(ungated_parameters[1:])),
            "semantic_anchor_train_auroc": float(roc_auc_score(train_y, semantic_anchor_train)),
            "backbone_oof_train_auroc": float(roc_auc_score(train_y, base_oof)),
            "residual_train_auroc": float(roc_auc_score(train_y, train_final_scores)),
        }
        print(
            f"  backbone={detection_metrics(validation_y, base_validation)['auroc']:.4f} "
            f"residual={detection_metrics(validation_y, final_scores)['auroc']:.4f} "
            f"garden={detection_metrics(validation_y, garden_scores)['auroc']:.4f}",
            flush=True,
        )

    output_tag = f"_{args.output_tag}" if args.output_tag else ""
    output = OUT_DIR / f"garden_reliability_gated_{'-'.join(names)}{output_tag}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    score_output = output.with_name(output.stem + "_scores.csv")
    with score_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    train_score_output = output.with_name(output.stem + "_train_scores.csv")
    with train_score_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(train_score_rows[0]))
        writer.writeheader()
        writer.writerows(train_score_rows)
    operating_output = output.with_name(output.stem + "_operating.csv")
    with operating_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(operating_rows[0]))
        writer.writeheader()
        writer.writerows(operating_rows)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "datasets": names,
                "method": "graph-feature backbone plus reliability-gated PF residual",
                "score_variant": args.score_variant,
                "feature_variant": args.feature_variant,
                "architecture": args.architecture,
                "policy": args.policy,
                "base_channels": BASE_CHANNELS,
                "base_c": args.base_c,
                "graph_features": list(GRAPH_V2_INDICES),
                "support_density_guard": {
                    "ratio": "(1+support_edges)/(1+candidates)",
                    "semantic_weight": "0.5*ratio/(1+ratio)",
                    "threshold": None,
                },
                "selection_by_validation": False,
                "operating_threshold": {
                    "source": "train ID scores only",
                    "quantile": args.train_id_quantile,
                },
                "synthetic_data": False,
                "configs": configs,
                "output": str(output.relative_to(ROOT)),
                "scores": str(score_output.relative_to(ROOT)),
                "train_scores": str(train_score_output.relative_to(ROOT)),
                "operating": str(operating_output.relative_to(ROOT)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output} rows={len(result_rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        default="2wikimultihopqa,fever,hotpotqa,iirc,locomo,longmemeval,multifc,multihoprag,musique",
    )
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--base-c", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--feature-variant", default="")
    parser.add_argument("--architecture", choices=["af-garden", "pf-garden"], default="pf-garden")
    parser.add_argument("--policy", choices=["fixed", "shared"], default="shared")
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--train-id-quantile", type=float, default=0.95)
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    parser.add_argument("--score-variant", choices=["guarded-blend", "residual-first"], default="residual-first")
    run(parser.parse_args())
