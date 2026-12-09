"""
Adaptive Component Activation (ACA) core module for GARDEN.

ACA scores fixed detector-capacity candidates on a validation set. The formal
GARDEN gate is Flat-Full over the complete component dictionary; Pruned-Flat and
Stacked-Pruned are retained as validation-only audit candidates. Legacy
experimental utilities are kept below for archived runs.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def fpr_at_95_tpr(labels, scores):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return float(np.min(fpr[mask]))


def _fit_lr_fast(X, y, feature_indices, max_iter=1000):
    """Lightweight LR fit on the provided feature indices."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_sel = X[:, feature_indices]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sel)
    clf = LogisticRegression(max_iter=max_iter, class_weight="balanced")
    clf.fit(X_scaled, y)
    return clf, scaler


def _lr_score_fast(model, X, feature_indices):
    clf, scaler = model
    X_sel = X[:, feature_indices]
    X_scaled = scaler.transform(X_sel)
    return clf.predict_proba(X_scaled)[:, 1]


def evaluate_auroc(labels, types, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    overall = roc_auc_score(labels, scores)
    joint_mask = np.asarray([(t == "id" or t == "joint_ood") for t in types])
    if len(set(labels[joint_mask].tolist())) == 2:
        joint = roc_auc_score(labels[joint_mask], scores[joint_mask])
    else:
        joint = overall
    semantic_mask = np.asarray([(t == "id" or t == "semantic_ood") for t in types])
    if len(set(labels[semantic_mask].tolist())) == 2:
        semantic = roc_auc_score(labels[semantic_mask], scores[semantic_mask])
    else:
        semantic = overall
    return overall, joint, semantic


def _cv_score_fast(X, y, types, feature_indices, criterion="joint_weighted", n_splits=5, random_state=42):
    """K-fold CV AUROC for a given feature set."""
    from sklearn.model_selection import StratifiedKFold
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if len(set(y.tolist())) < 2:
        raise ValueError("Cross-validation scoring requires both ID and OOD validation labels.")
    _, counts = np.unique(y, return_counts=True)
    fold_count = min(int(n_splits), int(counts.min()))
    if fold_count < 2:
        raise ValueError(
            f"Cross-validation scoring requires at least two samples per class; class counts={counts.tolist()}."
        )
    skf = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=random_state)
    fold_scores = []
    for train_idx, val_idx in skf.split(X, y):
        model = _fit_lr_fast(X[train_idx], y[train_idx], feature_indices)
        scores = _lr_score_fast(model, X[val_idx], feature_indices)
        overall, joint, semantic = evaluate_auroc(y[val_idx], [types[i] for i in val_idx], scores)
        if criterion == "joint_weighted":
            fold_scores.append(0.4 * overall + 0.6 * joint)
        elif criterion == "failure_balanced":
            fold_scores.append((overall + joint + semantic) / 3.0)
        elif criterion == "overall":
            fold_scores.append(overall)
        else:
            raise ValueError(f"Unknown criterion: {criterion}")
    return float(np.mean(fold_scores))


def adaptive_component_selection(val_features, val_labels, val_types, components, base="semantic", criterion="joint_weighted", use_cv=True, n_splits=5):
    """
    Greedy forward selection of components.

    Parameters
    ----------
    val_features : np.ndarray, shape (n_val, n_features)
    val_labels : np.ndarray, shape (n_val,)
    val_types : list[str]
    components : dict[str, List[int]]
    base : str
        Name of the base component that is always included.
    criterion : str
        "joint_weighted" = 0.4*overall + 0.6*joint_ood
        "overall" = overall AUROC
    use_cv : bool
        If True, use k-fold CV on validation set to score candidates.
        This avoids overfitting the validation set during component selection.
    n_splits : int
        Number of CV folds when use_cv=True.

    Returns
    -------
    selected_names : list[str]
    selected_indices : list[int]
    best_score : float
    score_history : list[(name, score)]
    """
    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)

    if base not in components:
        raise ValueError(f"Base component '{base}' not found in components.")

    def score_model(indices):
        if len(indices) == 0:
            raise ValueError("ACA cannot score an empty feature set.")
        if use_cv:
            return _cv_score_fast(val_features, val_labels, val_types, indices, criterion=criterion, n_splits=n_splits)
        model = _fit_lr_fast(val_features, val_labels, indices)
        scores = _lr_score_fast(model, val_features, indices)
        overall, joint, semantic = evaluate_auroc(val_labels, val_types, scores)
        if criterion == "joint_weighted":
            return 0.4 * overall + 0.6 * joint
        if criterion == "failure_balanced":
            return (overall + joint + semantic) / 3.0
        if criterion == "overall":
            return overall
        raise ValueError(f"Unknown criterion: {criterion}")

    selected = list(components[base])
    selected_names = [base]
    best_score = score_model(selected)
    score_history = [(base, best_score)]

    remaining = [k for k in components if k != base]

    while remaining:
        best_candidate = None
        best_candidate_score = best_score
        best_candidate_indices = None

        for name in remaining:
            candidate_indices = sorted(set(selected + components[name]))
            score = score_model(candidate_indices)
            if score > best_candidate_score:
                best_candidate_score = score
                best_candidate = name
                best_candidate_indices = candidate_indices

        if best_candidate is None:
            break

        selected = best_candidate_indices
        selected_names.append(best_candidate)
        best_score = best_candidate_score
        score_history.append((best_candidate, best_score))
        remaining.remove(best_candidate)

    # Backward pruning: remove components that don't improve CV score
    improved = True
    while improved and len(selected_names) > 1:
        improved = False
        for i in range(len(selected_names) - 1, 0, -1):
            name_to_remove = selected_names[i]
            pruned_names = selected_names[:i] + selected_names[i + 1:]
            pruned_indices = sorted(set(idx for n in pruned_names for idx in components[n]))
            pruned_score = score_model(pruned_indices)
            if pruned_score >= best_score - 1e-6:
                selected_names = pruned_names
                selected = pruned_indices
                best_score = pruned_score
                score_history.append((f"-{name_to_remove}", best_score))
                improved = True
                break

    return selected_names, selected, best_score, score_history


def adaptive_component_selection_stabilized(val_features, val_labels, val_types, components, base="semantic", criterion="joint_weighted", use_cv=True, n_splits=5, n_bootstrap=5, bootstrap_threshold=0.5):
    """
    Bootstrap-stabilized ACA (BS-ACA).

    Runs standard ACA on `n_bootstrap` bootstrap samples of the validation set,
    then selects components that appear in at least `bootstrap_threshold` fraction
    of the bootstrap runs. This reduces the chance that a useful component is
    discarded because of a single noisy validation split.

    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap replicates (default 5).
    bootstrap_threshold : float
        Fraction of bootstrap runs a component must appear in to be selected
        (default 0.5).

    Returns
    -------
    Same signature as adaptive_component_selection.
    """
    from sklearn.utils import resample

    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    n_val = len(val_labels)

    if base not in components:
        raise ValueError(f"Base component '{base}' not found in components.")

    component_counts = {name: 0 for name in components if name != base}

    for b in range(n_bootstrap):
        idx = resample(range(n_val), random_state=b)
        boot_features = val_features[idx]
        boot_labels = val_labels[idx]
        boot_types = [val_types[i] for i in idx]
        sel_names, _, _, _ = adaptive_component_selection(
            boot_features, boot_labels, boot_types, components,
            base=base, criterion=criterion, use_cv=use_cv, n_splits=n_splits,
        )
        for name in sel_names:
            if name in component_counts:
                component_counts[name] += 1

    selected_names = [base]
    selected_indices = list(components[base])
    for name, count in sorted(component_counts.items(), key=lambda x: -x[1]):
        if count >= int(np.ceil(bootstrap_threshold * n_bootstrap)):
            selected_names.append(name)
            selected_indices = sorted(set(selected_indices + components[name]))

    best_score = _cv_score_fast(val_features, val_labels, val_types, selected_indices, criterion=criterion, n_splits=n_splits)
    score_history = [(name, float(count / n_bootstrap)) for name, count in sorted(component_counts.items(), key=lambda x: -x[1])]
    return selected_names, selected_indices, best_score, score_history


def adaptive_component_selection_exhaustive(val_features, val_labels, val_types, components, base="auto", criterion="joint_weighted", use_cv=True, n_splits=5):
    """
    Exhaustive subset search over all component combinations.

    Unlike greedy forward selection, this evaluates every possible non-empty
    subset of components (using k-fold CV) and returns the subset with the
    highest validation score. This avoids path-dependence where a useful
    component is discarded because it appears redundant with an earlier-selected
    component. Passing a concrete `base` keeps that component mandatory; the
    formal scripts use base="auto" so semantic evidence is not forced when the
    acquisition-gain signal is more reliable.

    Complexity is O(2^m) where m = len(components). The formal component
    dictionaries are small and fixed before validation, so this remains
    trivial compared with feature extraction.
    """
    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)

    auto_base = base is None or base == "auto"
    if not auto_base and base not in components:
        raise ValueError(f"Base component '{base}' not found in components.")

    best_score = -1.0
    best_names = []
    best_indices = []
    score_history = []

    if auto_base:
        component_names = list(components)
        masks = range(1, 1 << len(component_names))
    else:
        remaining = [k for k in components if k != base]
        component_names = [base] + remaining
        masks = range(1 << len(remaining))

    for mask in masks:
        if auto_base:
            subset_names = [component_names[i] for i in range(len(component_names)) if mask & (1 << i)]
        else:
            subset_names = [base]
            for i, name in enumerate(component_names[1:]):
                if mask & (1 << i):
                    subset_names.append(name)
        subset_indices = sorted({idx for name in subset_names for idx in components[name]})

        score = _cv_score_fast(val_features, val_labels, val_types, subset_indices, criterion=criterion, n_splits=n_splits)
        score_history.append(("+".join(subset_names), float(score)))
        if score > best_score:
            best_score = score
            best_names = subset_names
            best_indices = subset_indices

    score_history = sorted(score_history, key=lambda item: item[1], reverse=True)[:10]
    return best_names, best_indices, best_score, score_history


def build_garden_detector(val_features, val_labels, selected_indices, max_iter=1000, Cs=5):
    """Fit final GARDEN LR on selected indices with auto-tuned regularization."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler

    _, counts = np.unique(np.asarray(val_labels, dtype=np.int64), return_counts=True)
    cv_folds = min(3, int(counts.min())) if len(counts) == 2 else 0
    if cv_folds < 2:
        raise ValueError(f"GARDEN LR requires at least two validation samples per class; class counts={counts.tolist()}.")
    X_sel = val_features[:, selected_indices]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sel)
    clf = LogisticRegressionCV(
        Cs=Cs,
        cv=cv_folds,
        max_iter=max_iter,
        class_weight="balanced",
        scoring="roc_auc",
        solver="lbfgs",
    )
    clf.fit(X_scaled, val_labels)
    return clf, scaler


def build_stacked_garden_detector(val_features, val_labels, selected_names, selected_indices, components, max_iter=1000, meta_cv=3):
    """
    Fit a stacked GARDEN detector where each selected component gets its own LR,
    and a meta-LR combines their out-of-fold predictions. This prevents a single
    noisy feature from corrupting the entire model and avoids overfitting the
    meta-learner to the base models' training predictions.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    n_val = len(val_labels)
    _, counts = np.unique(val_labels, return_counts=True)
    meta_folds = min(int(meta_cv), int(counts.min())) if len(counts) == 2 else 0
    if meta_folds < 2:
        raise ValueError(f"Stacked GARDEN requires at least two validation samples per class; class counts={counts.tolist()}.")

    # Train base models on full validation data (for test scoring)
    base_models = []
    base_scalers = []
    for name in selected_names:
        comp_indices = components[name]
        X_sel = val_features[:, comp_indices]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sel)
        clf = LogisticRegression(max_iter=max_iter, class_weight="balanced", solver="lbfgs")
        clf.fit(X_scaled, val_labels)
        base_models.append(clf)
        base_scalers.append(scaler)

    # Generate out-of-fold meta-features for meta-learner training
    val_meta_features = []
    skf = StratifiedKFold(n_splits=meta_folds, shuffle=True, random_state=42)
    for name in selected_names:
        comp_indices = components[name]
        X_sel = val_features[:, comp_indices]
        oof_preds = np.zeros(n_val)
        for train_idx, fold_val_idx in skf.split(X_sel, val_labels):
            fold_scaler = StandardScaler()
            X_train = fold_scaler.fit_transform(X_sel[train_idx])
            X_val = fold_scaler.transform(X_sel[fold_val_idx])
            fold_clf = LogisticRegression(max_iter=max_iter, class_weight="balanced", solver="lbfgs")
            fold_clf.fit(X_train, val_labels[train_idx])
            oof_preds[fold_val_idx] = fold_clf.predict_proba(X_val)[:, 1]
        val_meta_features.append(oof_preds)

    val_meta = np.column_stack(val_meta_features)
    meta_scaler = StandardScaler()
    val_meta_scaled = meta_scaler.fit_transform(val_meta)
    meta_clf = LogisticRegression(max_iter=max_iter, class_weight="balanced", penalty="l1", solver="liblinear", C=0.5)
    meta_clf.fit(val_meta_scaled, val_labels)

    return base_models, base_scalers, meta_clf, meta_scaler


def stacked_garden_score(stacked_model, features, selected_names, components):
    base_models, base_scalers, meta_clf, meta_scaler = stacked_model
    features = np.asarray(features, dtype=np.float32)
    meta_features = []
    for clf, scaler, name in zip(base_models, base_scalers, selected_names):
        comp_indices = components[name]
        X_sel = features[:, comp_indices]
        X_scaled = scaler.transform(X_sel)
        meta_features.append(clf.predict_proba(X_scaled)[:, 1])
    meta = np.column_stack(meta_features)
    meta_scaled = meta_scaler.transform(meta)
    return meta_clf.predict_proba(meta_scaled)[:, 1]


def _garden_selection_score(overall, joint, semantic, criterion):
    if criterion == "joint_weighted":
        return float(0.4 * overall + 0.6 * joint)
    if criterion == "failure_balanced":
        return float((overall + joint + semantic) / 3.0)
    if criterion == "overall":
        return float(overall)
    raise ValueError(f"Unknown criterion: {criterion}")


def _garden_candidate_metrics(labels, types, scores, criterion):
    overall, joint, semantic = evaluate_auroc(labels, types, scores)
    return {
        "overall_auroc": float(overall),
        "joint_ood_auroc": float(joint),
        "semantic_ood_auroc": float(semantic),
        "selection_score": _garden_selection_score(overall, joint, semantic, criterion),
    }


def _oof_splitter(labels, n_splits=5, random_state=42):
    from sklearn.model_selection import StratifiedKFold

    labels = np.asarray(labels, dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        raise ValueError("Out-of-fold selection requires both ID and OOD validation labels.")
    _, counts = np.unique(labels, return_counts=True)
    fold_count = min(int(n_splits), int(counts.min()))
    if fold_count < 2:
        raise ValueError(
            f"Out-of-fold selection requires at least two validation samples per class; class counts={counts.tolist()}."
        )
    return StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=random_state)


def _lr_oof_scores(features, labels, feature_indices, n_splits=5):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.zeros(len(labels), dtype=np.float32)
    for train_idx, val_idx in _oof_splitter(labels, n_splits=n_splits).split(features, labels):
        model = build_garden_detector(features[train_idx], labels[train_idx], feature_indices)
        scores[val_idx] = garden_score(model, features[val_idx], feature_indices)
    return scores


def _stacked_oof_scores(features, labels, selected_names, selected_indices, components, n_splits=5):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.zeros(len(labels), dtype=np.float32)
    for train_idx, val_idx in _oof_splitter(labels, n_splits=n_splits).split(features, labels):
        model = build_stacked_garden_detector(
            features[train_idx],
            labels[train_idx],
            selected_names,
            selected_indices,
            components,
        )
        scores[val_idx] = stacked_garden_score(model, features[val_idx], selected_names, components)
    return scores


def _aca_family_oof_scores(
    features,
    labels,
    types,
    components,
    criterion,
    model_kind,
    base="auto",
    n_splits=3,
    inner_n_splits=3,
):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.zeros(len(labels), dtype=np.float32)
    for train_idx, val_idx in _oof_splitter(labels, n_splits=n_splits).split(features, labels):
        train_types = [types[i] for i in train_idx]
        fold_names, fold_indices, _, _ = adaptive_component_selection_exhaustive(
            features[train_idx],
            labels[train_idx],
            train_types,
            components,
            base=base,
            criterion=criterion,
            n_splits=inner_n_splits,
        )
        if model_kind == "pruned_flat":
            model = build_garden_detector(features[train_idx], labels[train_idx], fold_indices)
            scores[val_idx] = garden_score(model, features[val_idx], fold_indices)
        elif model_kind == "stacked_pruned":
            model = build_stacked_garden_detector(
                features[train_idx],
                labels[train_idx],
                fold_names,
                fold_indices,
                components,
            )
            scores[val_idx] = stacked_garden_score(model, features[val_idx], fold_names, components)
        else:
            raise ValueError(f"Unknown ACA family model kind: {model_kind}")
    return scores


def _subtype_training_mask(labels, types, subtype_token):
    labels = np.asarray(labels, dtype=np.int64)
    positive = np.asarray(
        [labels[i] == 1 and subtype_token in str(types[i]) for i in range(len(labels))],
        dtype=bool,
    )
    if np.any(positive):
        mask = (labels == 0) | positive
    else:
        mask = np.ones(len(labels), dtype=bool)
    if len(set(labels[mask].tolist())) != 2:
        raise ValueError(
            f"Evidence-Union head for subtype '{subtype_token}' requires both ID and OOD labels after masking."
        )
    return mask


def build_evidence_union_detector(
    val_features,
    val_labels,
    val_types,
    semantic_indices,
    boundary_indices,
    external_indices=None,
):
    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    semantic_indices = sorted({int(idx) for idx in semantic_indices})
    boundary_indices = sorted({int(idx) for idx in boundary_indices})
    external_indices = sorted({int(idx) for idx in (external_indices or [])})
    semantic_mask = _subtype_training_mask(val_labels, val_types, "semantic")
    boundary_mask = _subtype_training_mask(val_labels, val_types, "joint")
    semantic_model = build_garden_detector(val_features[semantic_mask], val_labels[semantic_mask], semantic_indices)
    boundary_model = build_garden_detector(val_features[boundary_mask], val_labels[boundary_mask], boundary_indices)
    external_model = None
    if external_indices:
        external_model = build_garden_detector(val_features[boundary_mask], val_labels[boundary_mask], external_indices)
    return {
        "semantic_model": semantic_model,
        "boundary_model": boundary_model,
        "external_model": external_model,
        "semantic_indices": semantic_indices,
        "boundary_indices": boundary_indices,
        "external_indices": external_indices,
    }


def evidence_union_parts(model, features):
    features = np.asarray(features, dtype=np.float32)
    semantic_p = garden_score(model["semantic_model"], features, model["semantic_indices"])
    boundary_p = garden_score(model["boundary_model"], features, model["boundary_indices"])
    external_p = np.ones_like(boundary_p, dtype=np.float32)
    if model.get("external_model") is not None:
        external_p = garden_score(model["external_model"], features, model["external_indices"])
    boundary_external_p = boundary_p * external_p
    union_p = 1.0 - (1.0 - semantic_p) * (1.0 - boundary_external_p)
    return {
        "semantic": semantic_p,
        "boundary": boundary_p,
        "external": external_p,
        "boundary_external": boundary_external_p,
        "union": union_p,
    }


def evidence_union_score(model, features):
    return evidence_union_parts(model, features)["union"]


def _evidence_union_oof_scores(
    features,
    labels,
    types,
    semantic_indices,
    boundary_indices,
    external_indices=None,
    n_splits=3,
    return_parts=False,
):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    parts = {
        "semantic": np.zeros(len(labels), dtype=np.float32),
        "boundary": np.zeros(len(labels), dtype=np.float32),
        "external": np.ones(len(labels), dtype=np.float32),
        "boundary_external": np.zeros(len(labels), dtype=np.float32),
        "union": np.zeros(len(labels), dtype=np.float32),
    }
    for train_idx, val_idx in _oof_splitter(labels, n_splits=n_splits).split(features, labels):
        train_types = [types[i] for i in train_idx]
        model = build_evidence_union_detector(
            features[train_idx],
            labels[train_idx],
            train_types,
            semantic_indices,
            boundary_indices,
            external_indices,
        )
        fold_parts = evidence_union_parts(model, features[val_idx])
        for key in parts:
            parts[key][val_idx] = fold_parts[key]
    return parts if return_parts else parts["union"]


def _median_or_none(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return None
    return float(np.median(values))


def _evidence_head_summary(labels, types, parts):
    labels = np.asarray(labels, dtype=np.int64)
    groups = {
        "id": labels == 0,
        "ood": labels == 1,
        "semantic_ood": np.asarray([labels[i] == 1 and "semantic" in str(types[i]) for i in range(len(labels))]),
        "joint_ood": np.asarray([labels[i] == 1 and "joint" in str(types[i]) for i in range(len(labels))]),
    }
    summary = {}
    for group, mask in groups.items():
        if not np.any(mask):
            continue
        summary[group] = {
            key: _median_or_none(np.asarray(values)[mask])
            for key, values in parts.items()
        }
    for key, values in parts.items():
        try:
            summary[f"{key}_overall_auroc"] = float(roc_auc_score(labels, values))
        except ValueError:
            summary[f"{key}_overall_auroc"] = None
    return summary


def build_evidence_margin_detector(val_features, margin_specs):
    val_features = np.asarray(val_features, dtype=np.float32)
    mean = val_features.mean(axis=0)
    std = val_features.std(axis=0)
    std[std < 1e-6] = 1.0
    normalized_specs = {}
    for head, specs in margin_specs.items():
        normalized = []
        for idx, direction in specs:
            direction = float(direction)
            if direction == 0.0:
                raise ValueError(f"Evidence-Margin direction cannot be zero for head={head}, idx={idx}.")
            normalized.append((int(idx), 1.0 if direction > 0 else -1.0))
        normalized_specs[head] = normalized
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "specs": normalized_specs,
    }


def _margin_head_score(features, model, head):
    specs = model["specs"].get(head, [])
    if not specs:
        return np.ones(len(features), dtype=np.float32)
    z = (features - model["mean"]) / model["std"]
    terms = [direction * z[:, idx] for idx, direction in specs]
    margin = np.mean(np.vstack(terms), axis=0)
    margin = np.clip(margin, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-margin))).astype(np.float32)


def evidence_margin_parts(model, features):
    features = np.asarray(features, dtype=np.float32)
    semantic_p = _margin_head_score(features, model, "semantic")
    boundary_p = _margin_head_score(features, model, "boundary")
    external_p = _margin_head_score(features, model, "external")
    boundary_external_p = boundary_p * external_p
    union_p = 1.0 - (1.0 - semantic_p) * (1.0 - boundary_external_p)
    return {
        "semantic": semantic_p,
        "boundary": boundary_p,
        "external": external_p,
        "boundary_external": boundary_external_p,
        "union": union_p,
    }


def evidence_margin_score(model, features):
    return evidence_margin_parts(model, features)["union"]


def select_garden_detector_family(
    val_features,
    val_labels,
    val_types,
    components,
    aca_names,
    aca_indices,
    criterion="joint_weighted",
    selection_margin=0.01,
    n_splits=3,
    aca_base="auto",
    evidence_union_heads=None,
    evidence_margin_specs=None,
):
    """
    Fit the pre-registered GARDEN detector audit family on validation data.

    Candidate roles:
    - Flat-Full: balanced LR over the complete fixed component dictionary.
    - Pruned-Flat: balanced LR over the pruned component features.
    - Stacked-Pruned: v1 stacked calibrator over the pruned component groups.

    The formal score function returned for promoted runs is Flat-Full. The
    pruned and stacked candidates are scored with nested out-of-fold validation
    only, so the audit can report whether extra pruning or capacity would have
    helped without changing the deployed feature dictionary.
    """
    val_features = np.asarray(val_features, dtype=np.float32)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    full_indices = sorted({int(idx) for indices in components.values() for idx in indices})
    pruned_indices = list(map(int, aca_indices))

    flat_full = build_garden_detector(val_features, val_labels, full_indices)
    pruned_flat = build_garden_detector(val_features, val_labels, pruned_indices)
    stacked_pruned = build_stacked_garden_detector(val_features, val_labels, aca_names, pruned_indices, components)
    evidence_union = None
    if evidence_union_heads is not None:
        evidence_union = build_evidence_union_detector(
            val_features,
            val_labels,
            val_types,
            evidence_union_heads["semantic"],
            evidence_union_heads["boundary"],
            evidence_union_heads.get("external"),
        )
    evidence_margin = None
    if evidence_margin_specs is not None:
        evidence_margin = build_evidence_margin_detector(val_features, evidence_margin_specs)

    flat_full_scores = _lr_oof_scores(val_features, val_labels, full_indices, n_splits=n_splits)
    pruned_flat_scores = _aca_family_oof_scores(
        val_features,
        val_labels,
        val_types,
        components,
        criterion,
        "pruned_flat",
        base=aca_base,
        n_splits=n_splits,
    )
    stacked_scores = _aca_family_oof_scores(
        val_features,
        val_labels,
        val_types,
        components,
        criterion,
        "stacked_pruned",
        base=aca_base,
        n_splits=n_splits,
    )
    evidence_union_scores = None
    evidence_union_head_summary = None
    if evidence_union_heads is not None:
        evidence_union_oof_parts = _evidence_union_oof_scores(
            val_features,
            val_labels,
            val_types,
            evidence_union_heads["semantic"],
            evidence_union_heads["boundary"],
            evidence_union_heads.get("external"),
            n_splits=n_splits,
            return_parts=True,
        )
        evidence_union_scores = evidence_union_oof_parts["union"]
        evidence_union_head_summary = _evidence_head_summary(val_labels, val_types, evidence_union_oof_parts)
    evidence_margin_scores = None
    evidence_margin_head_summary = None
    if evidence_margin is not None:
        evidence_margin_parts_val = evidence_margin_parts(evidence_margin, val_features)
        evidence_margin_scores = evidence_margin_parts_val["union"]
        evidence_margin_head_summary = _evidence_head_summary(val_labels, val_types, evidence_margin_parts_val)

    candidates = {
        "flat_full": {
            "label": "Flat-Full",
            "model": flat_full,
            "indices": full_indices,
            "score_fn": lambda feats: garden_score(flat_full, feats, full_indices),
            "metrics": _garden_candidate_metrics(val_labels, val_types, flat_full_scores, criterion),
        },
        "pruned_flat": {
            "label": "Pruned-Flat",
            "model": pruned_flat,
            "indices": pruned_indices,
            "score_fn": lambda feats: garden_score(pruned_flat, feats, pruned_indices),
            "metrics": _garden_candidate_metrics(val_labels, val_types, pruned_flat_scores, criterion),
        },
        "stacked_pruned": {
            "label": "Stacked-Pruned",
            "model": stacked_pruned,
            "indices": pruned_indices,
            "score_fn": lambda feats: stacked_garden_score(stacked_pruned, feats, aca_names, components),
            "metrics": _garden_candidate_metrics(val_labels, val_types, stacked_scores, criterion),
        },
    }
    if evidence_union is not None:
        evidence_indices = sorted(
            set(evidence_union["semantic_indices"])
            | set(evidence_union["boundary_indices"])
            | set(evidence_union["external_indices"])
        )
        candidates["evidence_union"] = {
            "label": "Evidence-Union",
            "model": evidence_union,
            "indices": evidence_indices,
            "score_fn": lambda feats: evidence_union_score(evidence_union, feats),
            "metrics": _garden_candidate_metrics(val_labels, val_types, evidence_union_scores, criterion),
        }
        candidates["evidence_union"]["metrics"]["head_summary"] = evidence_union_head_summary
    if evidence_margin is not None:
        margin_indices = sorted(
            {
                int(idx)
                for specs in evidence_margin["specs"].values()
                for idx, _ in specs
            }
        )
        candidates["evidence_margin"] = {
            "label": "Evidence-Margin",
            "model": evidence_margin,
            "indices": margin_indices,
            "score_fn": lambda feats: evidence_margin_score(evidence_margin, feats),
            "metrics": _garden_candidate_metrics(val_labels, val_types, evidence_margin_scores, criterion),
        }
        candidates["evidence_margin"]["metrics"]["head_summary"] = evidence_margin_head_summary

    nonstack_keys = ["flat_full", "pruned_flat"]
    if evidence_union is not None:
        nonstack_keys.append("evidence_union")
    if evidence_margin is not None:
        nonstack_keys.append("evidence_margin")
    best_linear_key = max(nonstack_keys, key=lambda key: candidates[key]["metrics"]["selection_score"])
    linear_score = candidates[best_linear_key]["metrics"]["selection_score"]
    stacked_score = candidates["stacked_pruned"]["metrics"]["selection_score"]
    audit_best_key = "stacked_pruned" if stacked_score > linear_score + selection_margin else best_linear_key
    reported_key = "flat_full"

    serializable_candidates = {
        key: {
            "label": value["label"],
            "feature_indices": value["indices"],
            **value["metrics"],
        }
        for key, value in candidates.items()
    }
    selected = {
        "key": reported_key,
        "label": candidates[reported_key]["label"],
        "feature_indices": candidates[reported_key]["indices"],
        "selection_margin": float(selection_margin),
        "criterion": criterion,
        "validation_scoring": "out_of_fold",
        "aca_candidate_scoring": "nested_out_of_fold",
        "evidence_union_scoring": "out_of_fold" if evidence_union is not None else None,
        "evidence_margin_scoring": "fixed_direction_validation_margin" if evidence_margin is not None else None,
        "validation_folds": int(min(int(n_splits), int(np.unique(val_labels, return_counts=True)[1].min()))),
        "best_nonstack_key": best_linear_key,
        "audit_best_key": audit_best_key,
    }
    return candidates[reported_key]["score_fn"], selected, serializable_candidates


def garden_score(model, features, selected_indices):
    """Score with fitted GARDEN detector."""
    return _lr_score_fast(model, features, selected_indices)


# ---------------------------------------------------------------------------
# MC Dropout uncertainty estimation
# ---------------------------------------------------------------------------

class DropoutOODNet:
    """Lightweight MLP with dropout for OOD uncertainty estimation."""

    def __init__(self, input_dim, hidden_dim, dropout_p):
        import torch
        import torch.nn as nn
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1),
        )
        self._torch = torch
        self._nn = nn

    def __call__(self, x):
        return self.net(x).squeeze(-1)


def fit_mc_dropout(features, labels, val_indices, feature_indices, seed=13, hidden_dim=32, dropout_p=0.2, epochs=120, lr=0.003):
    """Train a small MLP with dropout on validation data."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    train_idx = sorted(val_indices)
    x = features[train_idx][:, feature_indices]
    y = labels[train_idx].astype(np.float32)
    if len(set(y.tolist())) != 2:
        raise ValueError("MC Dropout detector needs both ID and external-OOD labels.")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = DropoutOODNet(x_scaled.shape[1], hidden_dim, dropout_p)
    model.net = model.net.to(device)
    x_tensor = torch.from_numpy(x_scaled).to(device)
    y_tensor = torch.from_numpy(y).to(device)
    pos = float((y == 1.0).sum())
    neg = float((y == 0.0).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=1e-4)
    model.net.train()
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = model.net(x_tensor).squeeze(-1)
        loss = loss_fn(logits, y_tensor)
        loss.backward()
        opt.step()
        if (epoch + 1) % max(epochs // 4, 1) == 0:
            print(f"  mc-dropout epoch={epoch + 1}/{epochs} loss={float(loss.detach().cpu()):.4f}", flush=True)
    return scaler, model, feature_indices, device


def mc_dropout_scores(model_tuple, features, samples=30):
    """Run MC Dropout inference: return mean, variance, entropy per sample."""
    import torch
    scaler, model, idx, device = model_tuple
    x = scaler.transform(features[:, idx]).astype(np.float32)
    x_tensor = torch.from_numpy(x).to(device)
    probs = []
    model.net.train()
    with torch.no_grad():
        for _ in range(samples):
            probs.append(torch.sigmoid(model.net(x_tensor).squeeze(-1)).detach().cpu().numpy())
    arr = np.vstack(probs)
    mean = arr.mean(axis=0)
    var = arr.var(axis=0)
    entropy = -(mean * np.log(mean + 1e-8) + (1.0 - mean) * np.log(1.0 - mean + 1e-8))
    return mean, var, entropy


# ---------------------------------------------------------------------------
# Incremental OOD detection: online threshold update
# ---------------------------------------------------------------------------

def _threshold_operating_metrics(scores, labels, threshold):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    preds = (scores >= threshold).astype(np.int64)
    tp = float(((preds == 1) & (labels == 1)).sum())
    fp = float(((preds == 1) & (labels == 0)).sum())
    tn = float(((preds == 0) & (labels == 0)).sum())
    fn = float(((preds == 0) & (labels == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tnr = tn / (fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
    balanced_acc = 0.5 * (tpr + tnr)
    return balanced_acc, tpr, fpr, acc


def select_operating_threshold(scores, labels):
    """Choose the validation threshold by balanced accuracy, breaking ties by lower FPR."""
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if len(scores) != len(labels):
        raise ValueError(f"Threshold selection got {len(scores)} scores and {len(labels)} labels.")
    if len(set(labels.tolist())) != 2:
        raise ValueError("Threshold selection requires both ID and OOD labels.")
    candidates = np.unique(scores)
    best = None
    best_threshold = None
    for threshold in candidates:
        balanced_acc, tpr, fpr, acc = _threshold_operating_metrics(scores, labels, float(threshold))
        key = (balanced_acc, -fpr, tpr, acc)
        if best is None or key > best:
            best = key
            best_threshold = float(threshold)
    if best_threshold is None:
        raise ValueError("Unable to select an operating threshold from validation scores.")
    return best_threshold


def update_ood_threshold_incremental(val_scores, val_labels, old_threshold, new_samples, new_labels, max_window=1000):
    """
    Incrementally update the OOD threshold when new memories arrive.

    Parameters
    ----------
    val_scores : np.ndarray
        Existing validation scores (sliding window).
    val_labels : np.ndarray
        Existing validation labels.
    old_threshold : float
        Previous threshold.
    new_samples : np.ndarray
        Scores of newly arrived validation queries.
    new_labels : np.ndarray
        Labels of newly arrived validation queries.
    max_window : int
        Maximum size of the sliding validation window.

    Returns
    -------
    new_threshold : float
        Updated threshold.
    updated_val_scores : np.ndarray
        Updated validation score window.
    updated_val_labels : np.ndarray
        Updated validation label window.
    """
    val_scores = np.asarray(val_scores)
    val_labels = np.asarray(val_labels)
    new_samples = np.asarray(new_samples)
    new_labels = np.asarray(new_labels)

    # Append new samples
    updated_scores = np.concatenate([val_scores, new_samples])
    updated_labels = np.concatenate([val_labels, new_labels])

    # Sliding window: keep most recent max_window samples
    if len(updated_scores) > max_window:
        updated_scores = updated_scores[-max_window:]
        updated_labels = updated_labels[-max_window:]

    candidate_threshold = select_operating_threshold(updated_scores, updated_labels)
    candidate_bal, candidate_tpr, candidate_fpr, candidate_acc = _threshold_operating_metrics(
        updated_scores, updated_labels, candidate_threshold
    )
    old_bal, old_tpr, old_fpr, old_acc = _threshold_operating_metrics(updated_scores, updated_labels, old_threshold)
    nondecreasing_ba = candidate_bal >= old_bal
    nonincreasing_fpr = candidate_fpr <= old_fpr
    strictly_better = (
        candidate_bal > old_bal
        or candidate_fpr < old_fpr
        or candidate_tpr > old_tpr
        or candidate_acc > old_acc
    )
    new_threshold = (
        candidate_threshold
        if nondecreasing_ba and nonincreasing_fpr and strictly_better
        else float(old_threshold)
    )

    return new_threshold, updated_scores, updated_labels


def incremental_ood_simulation(
    method_scores,
    labels,
    test_indices,
    validation_scores,
    validation_labels,
    timestamps=None,
    batch_size=100,
    max_window=1000,
):
    """
    Simulate incremental OOD detection on time-ordered test queries.
    Compares a static validation threshold against a sliding-window
    incremental threshold updated after every batch.

    Parameters
    ----------
    method_scores : dict[str, list or np.ndarray]
        OOD scores for each method. Arrays may be full-dataset length when
        test_indices refer to original rows, or test-split length when
        test_indices are 0..n_test-1.
    labels : np.ndarray
        Binary labels (1 = OOD). May be full-dataset length or test-split length.
    test_indices : iterable[int]
        Indices belonging to the test split.
    validation_scores : dict[str, list or np.ndarray]
        Validation OOD scores for the same methods. These initialize both the
        static threshold and the sliding-window threshold; test labels are never
        used to choose the initial threshold.
    validation_labels : np.ndarray
        Binary validation labels aligned with validation_scores values.
    timestamps : np.ndarray or None
        Optional timestamps for ordering; if None, uses sorted(test_indices).
    batch_size : int
        Number of queries processed between threshold updates.
    max_window : int
        Maximum size of the sliding validation window.

    Returns
    -------
    list[dict]
        Rows with static vs. incremental threshold metrics for each method.
    """
    if validation_scores is None or validation_labels is None:
        raise ValueError("incremental_ood_simulation requires validation_scores and validation_labels.")
    idx = np.asarray(sorted(test_indices))
    labels_arr = np.asarray(labels, dtype=np.float32)
    y = labels_arr[idx]
    val_labels_arr = np.asarray(validation_labels, dtype=np.float32)
    if len(set(val_labels_arr.tolist())) != 2:
        raise ValueError("Incremental simulation requires validation labels containing both ID and OOD samples.")
    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64)[idx]
        order = np.argsort(ts)
    else:
        order = np.arange(len(idx))
    y_ord = y[order]

    rows = []
    for method, scores in method_scores.items():
        if method not in validation_scores:
            raise ValueError(f"Missing validation scores for incremental method '{method}'.")
        s = np.asarray(scores, dtype=np.float32)[idx]
        s_ord = s[order]
        val_scores = np.asarray(validation_scores[method], dtype=np.float32)
        if len(val_scores) != len(val_labels_arr):
            raise ValueError(
                f"Validation scores for '{method}' have length {len(val_scores)}, "
                f"but validation_labels has length {len(val_labels_arr)}."
            )
        n = len(y_ord)

        static_thresh = select_operating_threshold(val_scores, val_labels_arr)

        window_scores = val_scores[-max_window:].copy()
        window_labels = val_labels_arr[-max_window:].copy()
        inc_thresh = static_thresh

        static_preds_all = []
        inc_preds_all = []
        y_all = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_y = y_ord[start:end]
            batch_s = s_ord[start:end]
            y_all.extend(batch_y.tolist())
            static_preds_all.extend((batch_s >= static_thresh).astype(np.float32).tolist())
            inc_preds_all.extend((batch_s >= inc_thresh).astype(np.float32).tolist())
            inc_thresh, window_scores, window_labels = update_ood_threshold_incremental(
                window_scores, window_labels, inc_thresh,
                batch_s, batch_y,
                max_window=max_window,
            )

        if not y_all:
            raise ValueError(f"Incremental simulation for '{method}' has no test samples.")

        y_all = np.array(y_all)
        static_preds = np.array(static_preds_all)
        inc_preds = np.array(inc_preds_all)

        def _metrics(y_true, preds):
            tp = float(((preds == 1) & (y_true == 1)).sum())
            fp = float(((preds == 1) & (y_true == 0)).sum())
            tn = float(((preds == 0) & (y_true == 0)).sum())
            fn = float(((preds == 0) & (y_true == 1)).sum())
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
            return tpr, fpr, acc

        static_tpr, static_fpr, static_acc = _metrics(y_all, static_preds)
        inc_tpr, inc_fpr, inc_acc = _metrics(y_all, inc_preds)
        if len(set(y_all.tolist())) != 2:
            raise ValueError(f"Incremental simulation for '{method}' requires both ID and OOD test labels.")
        stream_auroc = float(roc_auc_score(y_all, s_ord))

        rows.append({
            "method": method,
            "stream_auroc": stream_auroc,
            "static_threshold": static_thresh,
            "incremental_threshold_final": inc_thresh,
            "static_tpr": static_tpr,
            "static_fpr": static_fpr,
            "static_accuracy": static_acc,
            "incremental_tpr": inc_tpr,
            "incremental_fpr": inc_fpr,
            "incremental_accuracy": inc_acc,
            "test_queries": len(y_all),
        })
    return rows
