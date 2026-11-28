"""Train a hazard model on a matrix: tune, cross-validate, compare, calibrate, fit.

Every step works on spatial folds (:mod:`limen_ml.folds`), the same folds for
all, because comparing two models on two partitions measures the luck of the
partition. The pieces, in the order a training run uses them:

1. :func:`tune`: Optuna (TPE, seeded) over LightGBM, maximising the AUC-PR
   averaged across folds;
2. :func:`cross_validate`: the tuned model on each fold, its AUC-PR, Brier and
   the out-of-fold probabilities;
3. :func:`compare_algorithms`: a random forest, a standardised logistic
   regression (the linear reference: if boosting does not beat it, the
   non-linear structure buys nothing) and LightGBM, on the same folds;
4. :func:`fit_isotonic` on the out-of-fold probabilities, and :func:`fit_final`
   on all the data;
5. :func:`shap_explainer` for the breakdown of a score.

No tracking, no registry, no database: the application logs what it wants
where it wants. Needs the ``train`` extra (LightGBM, scikit-learn, Optuna,
SHAP).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from limen_ml.folds import class_weight, fold_index
from limen_ml.matrix import TrainingMatrix
from limen_ml.metrics import auc_pr

log = logging.getLogger(__name__)

#: The seed of the cross-validated models, as Limen has always used it.
CV_SEED = 42
#: The fewest rows a training run accepts.
MIN_SAMPLES = 20


def too_few(labels: Sequence[int | bool]) -> bool:
    """Whether a training set is too small or has a single class."""
    return len(labels) < MIN_SAMPLES or {int(v) for v in labels} != {0, 1}


def lightgbm_params(params: dict[str, Any], y: Any, *, seed: int) -> dict[str, Any]:
    """``params`` with the fixed settings: binary, balanced, deterministic, seeded."""
    w = class_weight(y)
    return {
        **params,
        "objective": "binary",
        "verbosity": -1,
        "scale_pos_weight": w[1] / w[0],
        "deterministic": True,
        "force_row_wise": True,
        "seed": seed,
    }


def objective(matrix: TrainingMatrix, folds: Sequence[Sequence[str]]) -> Any:
    """The Optuna objective: AUC-PR of LightGBM averaged across the spatial folds.

    A fold whose validation part is empty or has no event is skipped; with none
    left the trial scores 0.
    """
    import lightgbm as lgb
    import optuna
    from sklearn.metrics import average_precision_score

    idx = fold_index(matrix.groups, folds)
    weights = class_weight(matrix.y)

    def run(trial: optuna.Trial) -> float:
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
            "seed": CV_SEED,
        }
        scores: list[float] = []
        for k in range(len(folds)):
            train, val = idx != k, idx == k
            if val.sum() == 0 or matrix.y[val].sum() == 0:
                continue
            model = lgb.LGBMClassifier(**params)
            model.fit(matrix.X[train], matrix.y[train])
            proba = np.asarray(model.predict_proba(matrix.X[val]))[:, 1]
            scores.append(float(average_precision_score(matrix.y[val], proba)))
        return float(np.mean(scores)) if scores else 0.0

    return run


def tune(
    matrix: TrainingMatrix,
    folds: Sequence[Sequence[str]],
    *,
    trials: int,
    timeout_s: float | None = None,
    seed: int = CV_SEED,
    study_name: str | None = None,
) -> dict[str, Any]:
    """The best LightGBM parameters found by a seeded TPE search."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=study_name,
    )
    study.optimize(objective(matrix, folds), n_trials=trials, timeout=timeout_s)
    return dict(study.best_params)


@dataclass(frozen=True, slots=True)
class CrossValidation:
    """The tuned model across the spatial folds."""

    auc_pr_mean: float
    auc_pr_std: float
    brier_mean: float
    #: The probability of each row from the model that did not see its fold.
    oof_prob: Any
    y: Any


def cross_validate(
    matrix: TrainingMatrix,
    folds: Sequence[Sequence[str]],
    params: dict[str, Any],
    *,
    seed: int = CV_SEED,
) -> CrossValidation:
    """Fit on all folds but one, predict that one, for each fold.

    A fold with no event gives probabilities but no AUC-PR or Brier.
    """
    import lightgbm as lgb
    from sklearn.metrics import brier_score_loss

    idx = fold_index(matrix.groups, folds)
    oof = np.zeros(len(matrix.y), dtype=float)
    aucs: list[float] = []
    briers: list[float] = []
    full = {**lightgbm_params(params, matrix.y, seed=seed), "metric": "average_precision"}
    for k in range(len(folds)):
        train, val = idx != k, idx == k
        if val.sum() == 0:
            continue
        model = lgb.LGBMClassifier(**full)
        model.fit(matrix.X[train], matrix.y[train])
        proba = np.asarray(model.predict_proba(matrix.X[val]))[:, 1]
        oof[val] = proba
        if matrix.y[val].sum() > 0:
            aucs.append(auc_pr(matrix.y[val], proba))
            briers.append(float(brier_score_loss(matrix.y[val], proba)))
    return CrossValidation(
        auc_pr_mean=float(np.mean(aucs)) if aucs else 0.0,
        auc_pr_std=float(np.std(aucs)) if aucs else 0.0,
        brier_mean=float(np.mean(briers)) if briers else 0.0,
        oof_prob=oof,
        y=matrix.y,
    )


def algorithm_candidates(y: Any, *, seed: int) -> dict[str, Any]:
    """The algorithms compared on the same folds: forest, logistic, LightGBM.

    The logistic regression is standardised (indices in [0, 1] and millimetres
    of rain live together) and imputes a missing value with the median plus a
    "was missing" column, so that not measured is not read as zero. The forest
    and LightGBM handle missing values themselves.
    """
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    w = class_weight(y)
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "gradient_boosting": lgb.LGBMClassifier(
            objective="binary",
            verbosity=-1,
            scale_pos_weight=w[1] / w[0],
            deterministic=True,
            force_row_wise=True,
            seed=seed,
            n_estimators=300,
        ),
    }


def compare_algorithms(
    matrix: TrainingMatrix, folds: Sequence[Sequence[str]], *, seed: int
) -> dict[str, dict[str, float]]:
    """AUC-PR and Brier of each candidate on the out-of-fold rows it could predict."""
    from sklearn.base import clone
    from sklearn.metrics import brier_score_loss

    idx = fold_index(matrix.groups, folds)
    out: dict[str, dict[str, float]] = {}
    for name, estimator in algorithm_candidates(matrix.y, seed=seed).items():
        oof = np.zeros(len(matrix.y), dtype=float)
        covered = np.zeros(len(matrix.y), dtype=bool)
        for k in range(len(folds)):
            train, val = idx != k, idx == k
            if val.sum() == 0 or matrix.y[train].sum() == 0:
                continue
            model = clone(estimator)
            model.fit(matrix.X[train], matrix.y[train])
            oof[val] = model.predict_proba(matrix.X[val])[:, 1]
            covered[val] = True
        if not covered.any():
            continue
        out[name] = {
            "auc_pr": auc_pr(matrix.y[covered], oof[covered]),
            "brier": float(brier_score_loss(matrix.y[covered], oof[covered])),
        }
    return out


def fit_final(matrix: TrainingMatrix, params: dict[str, Any], *, seed: int) -> Any:
    """LightGBM with the tuned parameters, fitted on every row."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(**lightgbm_params(params, matrix.y, seed=seed))
    model.fit(matrix.X, matrix.y)
    return model


def fit_isotonic(y_prob: Any, y_true: Any) -> Any:
    """An isotonic calibrator of probabilities, clipped outside the range it saw."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(y_prob, y_true)
    return iso


def shap_explainer(model: Any) -> Any | None:
    """A SHAP tree explainer of the model; ``None`` without SHAP or if it cannot build one."""
    try:
        import shap
    except ImportError:
        return None
    try:
        return shap.TreeExplainer(model)
    except Exception as exc:  # pragma: no cover - depends on the model
        log.debug("no SHAP explainer: %s", exc)
        return None


__all__ = [
    "CV_SEED",
    "MIN_SAMPLES",
    "CrossValidation",
    "algorithm_candidates",
    "compare_algorithms",
    "cross_validate",
    "fit_final",
    "fit_isotonic",
    "lightgbm_params",
    "objective",
    "shap_explainer",
    "too_few",
    "tune",
]
