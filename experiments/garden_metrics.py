"""Small, shared metrics used by GARDEN runners."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


_ANSWER_RE = re.compile(r"[a-z0-9]+")
_ANSWER_ARTICLES = {"a", "an", "the"}


def normalize_answer(text: object) -> list[str]:
    return [token for token in _ANSWER_RE.findall(str(text or "").lower()) if token not in _ANSWER_ARTICLES]


def exact_match(prediction: object, gold: object) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: object, gold: object) -> float:
    pred = normalize_answer(prediction)
    target = normalize_answer(gold)
    if not pred or not target:
        return float(pred == target)
    common = sum((min(pred.count(token), target.count(token)) for token in set(pred) & set(target)))
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(target)
    return float(2.0 * precision * recall / (precision + recall))


def qa_metrics(predictions: Sequence[object], gold_answers: Sequence[object]) -> dict[str, float]:
    if len(predictions) != len(gold_answers) or not predictions:
        raise ValueError("predictions and gold_answers must be non-empty and have equal length")
    return {
        "em": float(np.mean([exact_match(pred, gold) for pred, gold in zip(predictions, gold_answers)])),
        "f1": float(np.mean([token_f1(pred, gold) for pred, gold in zip(predictions, gold_answers)])),
    }


def evidence_metrics(
    gold_sets: Sequence[Iterable[object]], predicted_sets: Sequence[Iterable[object]]
) -> dict[str, float]:
    if len(gold_sets) != len(predicted_sets) or not gold_sets:
        raise ValueError("gold_sets and predicted_sets must be non-empty and have equal length")
    recalls = []
    complete = []
    hits = []
    for gold_items, predicted_items in zip(gold_sets, predicted_sets):
        gold = {str(item) for item in gold_items}
        predicted = {str(item) for item in predicted_items}
        if not gold:
            raise ValueError("Each evidence gold set must be non-empty")
        overlap = gold & predicted
        recalls.append(len(overlap) / len(gold))
        complete.append(float(gold <= predicted))
        hits.append(float(bool(overlap)))
    return {
        "gold_evidence_recall": float(np.mean(recalls)),
        "gold_evidence_set_coverage": float(np.mean(complete)),
        "gold_evidence_hit_rate": float(np.mean(hits)),
    }


def detection_metrics(labels: Sequence[int], scores: Sequence[float], bins: int = 10) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    raw_scores = np.asarray(scores, dtype=np.float64)
    probabilities = np.clip(raw_scores, 0.0, 1.0)
    if len(y) != len(raw_scores) or len(y) == 0 or len(set(y.tolist())) != 2:
        raise ValueError("labels and scores must be non-empty and contain both classes")
    fpr, tpr, _ = roc_curve(y, raw_scores)
    eligible = fpr[tpr >= 0.95]
    ece = 0.0
    for left, right in zip(np.linspace(0.0, 1.0, bins + 1)[:-1], np.linspace(0.0, 1.0, bins + 1)[1:]):
        mask = (probabilities >= left) & ((probabilities < right) if right < 1.0 else (probabilities <= right))
        if mask.any():
            ece += float(mask.mean()) * abs(float(probabilities[mask].mean()) - float(y[mask].mean()))
    return {
        "auroc": float(roc_auc_score(y, raw_scores)),
        "aupr": float(average_precision_score(y, raw_scores)),
        "fpr95": float(eligible.min()) if len(eligible) else 1.0,
        "ece": float(ece),
    }


def acquisition_metrics(
    before_scores: Sequence[float],
    after_scores: Sequence[float],
    gold_sets: Sequence[Iterable[object]] | None = None,
    acquired_sets: Sequence[Iterable[object]] | None = None,
) -> dict[str, float]:
    before = np.asarray(before_scores, dtype=np.float64)
    after = np.asarray(after_scores, dtype=np.float64)
    if len(before) == 0 or len(before) != len(after):
        raise ValueError("before_scores and after_scores must be non-empty and have equal length")
    result = {
        "ood_score_drop": float(np.mean(before - after)),
        "ood_score_drop_median": float(np.median(before - after)),
    }
    if gold_sets is not None or acquired_sets is not None:
        if gold_sets is None or acquired_sets is None:
            raise ValueError("gold_sets and acquired_sets must be provided together")
        result.update(evidence_metrics(gold_sets, acquired_sets))
    return result
