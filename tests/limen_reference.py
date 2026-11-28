"""Limen's training code, frozen at its main of 28 November 2026.

Copied from ``limen/ml/train.py`` (``_class_weight``, ``_objective_factory``,
``_cv_eval``, ``_algorithm_candidates``, ``_lightgbm_candidate``,
``_compare_algorithms``), ``limen/ml/dataset.py`` (``_flatten``, ``to_matrix``
without the hazard schema, ``matrix_sha``, ``prune_collinear``),
``limen/ml/feature_store.py`` (``spatial_block_folds``) and
``limen/ml/monitoring/drift.py``. Brier is the mean squared difference, as
Limen's ``brier_score`` computes it. Nothing is imported from Limen.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from limen_ml.matrix import TrainingMatrix


def auc_pr(y_true: Any, y_prob: Any) -> float:
    return float(average_precision_score(y_true, y_prob))


def brier_score(y_true: Any, y_prob: Any) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    return float(np.mean((yp - yt) ** 2))


def _class_weight(y: Any) -> dict[int, float]:
    """Inverse-frequency weight to compensate the heavy 0/1 imbalance."""

    counts = np.bincount(y, minlength=2)
    total = counts.sum()
    return {
        0: float(total / (2.0 * max(counts[0], 1))),
        1: float(total / (2.0 * max(counts[1], 1))),
    }


def _objective_factory(
    matrix: TrainingMatrix,
    fold_blocks: list[list[str]],
) -> Any:
    """Build the Optuna objective — AUC-PR averaged across spatial folds."""
    import lightgbm as lgb
    import optuna
    from sklearn.metrics import average_precision_score

    block_to_fold = {b: i for i, fold in enumerate(fold_blocks) for b in fold}
    fold_idx = np.array([block_to_fold.get(g, 0) for g in matrix.groups])
    weights = _class_weight(matrix.y)

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 50),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 5),
            "lambda_l1": trial.suggest_float("lambda_l1", 0.0, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 1.0),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "scale_pos_weight": weights[1] / weights[0],
            "deterministic": True,
            "force_row_wise": True,
            "seed": 42,
        }
        aucs: list[float] = []
        for k in range(len(fold_blocks)):
            train_mask = fold_idx != k
            val_mask = fold_idx == k
            if val_mask.sum() == 0 or matrix.y[val_mask].sum() == 0:
                continue
            model = lgb.LGBMClassifier(**params)
            model.fit(matrix.X[train_mask], matrix.y[train_mask])
            proba = np.asarray(model.predict_proba(matrix.X[val_mask]))[:, 1]
            aucs.append(float(average_precision_score(matrix.y[val_mask], proba)))
        return float(np.mean(aucs)) if aucs else 0.0

    return objective


def _cv_eval(
    matrix: TrainingMatrix, fold_blocks: list[list[str]], best_params: dict[str, Any]
) -> tuple[float, float, float, Any, Any]:
    """Run the final cross-validated evaluation with the tuned params.

    Returns ``(auc_pr_mean, auc_pr_std, brier_mean, oof_prob, oof_y)``.
    The out-of-fold probabilities + labels are the calibration training
    set for the isotonic regressor.
    """
    import lightgbm as lgb

    weights = _class_weight(matrix.y)
    block_to_fold = {b: i for i, fold in enumerate(fold_blocks) for b in fold}
    fold_idx = np.array([block_to_fold.get(g, 0) for g in matrix.groups])
    oof_prob = np.zeros(len(matrix.y), dtype=float)

    aucs: list[float] = []
    briers: list[float] = []
    for k in range(len(fold_blocks)):
        train_mask = fold_idx != k
        val_mask = fold_idx == k
        if val_mask.sum() == 0:
            continue
        params = dict(best_params)
        params.update(
            {
                "objective": "binary",
                "metric": "average_precision",
                "verbosity": -1,
                "scale_pos_weight": weights[1] / weights[0],
                "deterministic": True,
                "force_row_wise": True,
                "seed": 42,
            }
        )
        model = lgb.LGBMClassifier(**params)
        model.fit(matrix.X[train_mask], matrix.y[train_mask])
        proba = np.asarray(model.predict_proba(matrix.X[val_mask]))[:, 1]
        oof_prob[val_mask] = proba
        if matrix.y[val_mask].sum() > 0:
            aucs.append(auc_pr(matrix.y[val_mask], proba))
            briers.append(brier_score(matrix.y[val_mask], proba))
    return (
        float(np.mean(aucs)) if aucs else 0.0,
        float(np.std(aucs)) if aucs else 0.0,
        float(np.mean(briers)) if briers else 0.0,
        oof_prob,
        matrix.y,
    )


def _algorithm_candidates(seed: int, weights: dict[int, float]) -> dict[str, Any]:
    """I candidati da confrontare sulla **stessa** partizione CV (#68).

    Random Forest, gradient boosting e regressione logistica. XGBoost è nella
    lista della issue e **non** è qui: LightGBM occupa la stessa nicchia
    algoritmica — boosting su alberi, dataset tabellare di poche decine di
    migliaia di righe — ed è già una dipendenza. Un secondo GBDT darebbe un
    terzo numero senza una terza informazione, al prezzo di una dipendenza in
    più.

    MaxEnt resta fuori per la ragione che la issue stessa dà: su dati
    presence-only una Random Forest con un buon campionamento di fondo lo
    eguaglia, e il campionamento caso-controllo è quello che l'estrazione fa.

    La logistica non è un riempitivo: è il riferimento lineare obbligatorio,
    l'analogo di Caine per le frane. Se il boosting non la batte, la struttura
    non-lineare non sta comprando niente.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        # Standardizzata: la logistica senza scala dà coefficienti dominati
        # dalla feature con l'unità più grande, e qui convivono indici in
        # [0,1] e millimetri di pioggia.
        # La logistica non accetta i non misurati (#698): mediana più una
        # colonna «mancava», così non li legge come terreno fermo. Foresta e
        # boosting li gestiscono da soli.
        "logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "gradient_boosting": _lightgbm_candidate(seed, weights),
    }


def _lightgbm_candidate(seed: int, weights: dict[int, float]) -> Any:
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        objective="binary",
        verbosity=-1,
        scale_pos_weight=weights[1] / weights[0],
        deterministic=True,
        force_row_wise=True,
        seed=seed,
        n_estimators=300,
    )


def _compare_algorithms(
    matrix: TrainingMatrix, fold_blocks: list[list[str]], *, seed: int
) -> dict[str, dict[str, float]]:
    """AUC-PR e Brier di ogni candidato, sulla stessa partizione a blocchi.

    Stessi fold del modello finale: confrontare algoritmi su partizioni
    diverse misurerebbe la fortuna della partizione.
    """

    block_to_fold = {b: i for i, fold in enumerate(fold_blocks) for b in fold}
    fold_idx = np.array([block_to_fold.get(g, 0) for g in matrix.groups])
    weights = _class_weight(matrix.y)

    out: dict[str, dict[str, float]] = {}
    for name, estimator in _algorithm_candidates(seed, weights).items():
        oof = np.zeros(len(matrix.y), dtype=float)
        covered = np.zeros(len(matrix.y), dtype=bool)
        for k in range(len(fold_blocks)):
            train_mask = fold_idx != k
            val_mask = fold_idx == k
            if val_mask.sum() == 0 or matrix.y[train_mask].sum() == 0:
                continue
            from sklearn.base import clone

            model = clone(estimator)
            model.fit(matrix.X[train_mask], matrix.y[train_mask])
            oof[val_mask] = model.predict_proba(matrix.X[val_mask])[:, 1]
            covered[val_mask] = True
        if not covered.any():
            continue
        out[name] = {
            "auc_pr": auc_pr(matrix.y[covered], oof[covered]),
            "brier": brier_score(matrix.y[covered], oof[covered]),
        }
    return out


def _flatten(features: dict[str, Any]) -> dict[str, float]:
    """Appiattisce il vettore, ignorando ciò che non è un numero.

    Un `None` non entra: lo riempie `to_matrix` con `valore_assente`.

    Il dizionario delle feature porta anche gli **input grezzi** che servono a
    rigiocare il motore V1 sullo stesso campione — `landuse_code` è una
    stringa CLC. Sono provenienza, non colonne: senza questo filtro un
    `float("312")` andrebbe a buon fine e infilerebbe un codice di uso del
    suolo nella matrice come se fosse una grandezza continua.
    """
    flat: dict[str, float] = {}
    for top, child in features.items():
        if not isinstance(child, dict):
            continue
        for k, v in child.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            flat[f"{top}.{k}"] = float(v)
    return flat


def to_matrix(samples: Sequence[Any], names: tuple[str, ...], missing: Any) -> TrainingMatrix:
    rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []
    for s in samples:
        flat = _flatten(s.features)
        rows.append([flat.get(name, missing(name)) for name in names])
        labels.append(int(s.label))
        groups.append(s.split_block)
    return TrainingMatrix(
        feature_names=names,
        X=np.array(rows, dtype=float),
        y=np.array(labels, dtype=int),
        groups=tuple(groups),
    )


def matrix_sha(matrix: TrainingMatrix) -> str:
    """SHA-256 della matrice, per la riproducibilità richiesta dalla #68.

    Sui valori **arrotondati a nove decimali** e non sui byte grezzi: BLAS
    somma in ordine dipendente dal numero di thread, e una differenza
    nell'ultimo bit di mantissa cambierebbe l'hash senza che il dataset sia
    cambiato — un controllo che dà falsi allarmi non lo guarda più nessuno.
    Nove decimali stanno molto sotto la precisione di qualunque feature qui e
    molto sopra il rumore di somma.

    Include nomi, etichette e blocchi: due matrici con gli stessi numeri ma
    colonne diverse, o la stessa X con uno split diverso, non sono lo stesso
    dataset.
    """

    digest = hashlib.sha256()
    digest.update("|".join(matrix.feature_names).encode("utf-8"))
    digest.update(b"\x00")
    rounded = np.round(np.asarray(matrix.X, dtype=float), 9)
    digest.update(np.ascontiguousarray(rounded).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(matrix.y, dtype=np.int64)).tobytes())
    digest.update("|".join(matrix.groups).encode("utf-8"))
    return digest.hexdigest()


def prune_collinear(
    matrix: TrainingMatrix, *, threshold: float
) -> tuple[TrainingMatrix, list[tuple[str, str, float]]]:
    """Drop features whose |Pearson r| with an earlier feature exceeds
    ``threshold``. Canonical order is the priority: the first feature of
    a collinear pair survives. GBMs tolerate collinearity numerically,
    but it splits SHAP credit across twins and muddies the breakdown.

    Returns the pruned matrix + the dropped pairs ``(kept, dropped, r)``.
    """

    x = np.asarray(matrix.X, dtype=float)
    names = list(matrix.feature_names)
    # Zero-variance columns produce NaN correlations — treat as 0. Mascherata:
    # la correlazione di una colonna con dei non misurati (#698) si calcola
    # sulle righe dove entrambe sono misurate, invece di uscire NaN e quindi 0.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.ma.corrcoef(np.ma.masked_invalid(x), rowvar=False).filled(np.nan)
    corr = np.nan_to_num(corr, nan=0.0)

    dropped: list[tuple[str, str, float]] = []
    keep: list[int] = []
    for j in range(len(names)):
        twin = next(
            (i for i in keep if abs(corr[i, j]) > threshold),
            None,
        )
        if twin is None:
            keep.append(j)
        else:
            dropped.append((names[twin], names[j], float(corr[twin, j])))
    if not dropped:
        return matrix, []
    return (
        TrainingMatrix(
            feature_names=tuple(names[j] for j in keep),
            X=x[:, keep],
            y=matrix.y,
            groups=matrix.groups,
        ),
        dropped,
    )


def spatial_block_folds(blocks: list[str], k: int, *, rng_seed: int = 42) -> list[list[str]]:
    """Partition ``blocks`` into ``k`` disjoint groups for CV.

    Round-robin assignment after a deterministic shuffle — guarantees
    every fold contains a mix of geographic regions while keeping
    spatial autocorrelation between folds at zero (no leakage).
    """
    if k < 2:
        raise ValueError("k must be >= 2")
    if not blocks:
        return [[] for _ in range(k)]
    ordered = sorted(set(blocks))
    rng = random.Random(rng_seed)
    rng.shuffle(ordered)
    folds: list[list[str]] = [[] for _ in range(k)]
    for i, block in enumerate(ordered):
        folds[i % k].append(block)
    return folds


def _safe_log(x: float) -> float:
    return math.log(max(x, 1e-9))


def population_stability_index(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    n_buckets: int = 10,
) -> float:
    """PSI between two univariate distributions.

    Buckets are quantile-based on the reference. Empty buckets get a
    small floor to keep the log finite.
    """
    if not reference or not candidate:
        return 0.0

    sorted_ref = sorted(reference)
    bucket_edges = [
        sorted_ref[min(int(i / n_buckets * (len(sorted_ref) - 1)), len(sorted_ref) - 1)]
        for i in range(n_buckets + 1)
    ]
    # Force the last edge to be the max to capture the tail.
    bucket_edges[-1] = sorted_ref[-1]

    def _hist(values: Sequence[float]) -> list[float]:
        counts = [0] * n_buckets
        for v in values:
            for i in range(n_buckets):
                lo, hi = bucket_edges[i], bucket_edges[i + 1]
                if (v >= lo and v < hi) or (i == n_buckets - 1 and v == hi):
                    counts[i] += 1
                    break
        total = float(sum(counts)) or 1.0
        return [c / total for c in counts]

    ref_hist = _hist(reference)
    cand_hist = _hist(candidate)
    psi = 0.0
    for r, c in zip(ref_hist, cand_hist, strict=True):
        r_safe = max(r, 1e-6)
        c_safe = max(c, 1e-6)
        psi += (c_safe - r_safe) * (_safe_log(c_safe) - _safe_log(r_safe))
    # Defensive: PSI is sometimes negative due to floating-point noise.
    return float(max(psi, 0.0))


def ks_distance(reference: Sequence[float], candidate: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic ∈ [0, 1].

    Computes ``max_x |F_a(x) - F_b(x)|`` on the empirical CDFs. Ties
    between the two samples advance both pointers — important so the
    statistic is exactly zero on identical inputs.
    """
    if not reference or not candidate:
        return 0.0
    a = sorted(reference)
    b = sorted(candidate)
    n_a = float(len(a))
    n_b = float(len(b))
    i = j = 0
    ks = 0.0
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            i += 1
        elif a[i] > b[j]:
            j += 1
        else:
            # Equal values — advance both so identical samples → KS = 0.
            i += 1
            j += 1
        diff = abs(i / n_a - j / n_b)
        if diff > ks:
            ks = diff
    # Finish remaining tail.
    while i < len(a):
        i += 1
        diff = abs(i / n_a - j / n_b)
        if diff > ks:
            ks = diff
    while j < len(b):
        j += 1
        diff = abs(i / n_a - j / n_b)
        if diff > ks:
            ks = diff
    return float(ks)


def prediction_drift(reference_probs: Sequence[float], candidate_probs: Sequence[float]) -> float:
    """Absolute change in mean predicted probability."""
    if not reference_probs or not candidate_probs:
        return 0.0
    return float(
        abs(
            sum(candidate_probs) / len(candidate_probs)
            - sum(reference_probs) / len(reference_probs)
        )
    )
