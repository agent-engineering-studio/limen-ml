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

The summaries of :class:`CrossValidation` keep Limen's published reading (0.0
when no fold could be measured). Its ``folds`` and the ``*_strict`` properties
say what was measured and on what (#14); :func:`calibrate_apart` keeps the
calibrator, the conformal set and the test apart.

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
from limen_ml.metrics import ConformalBand, auc_pr, brier, check_binary, conformal_bands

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
class FoldResult:
    """One fold: its rows and events, and what could be measured on it.

    ``auc_pr`` is ``None`` without an event (there is no curve). ``brier``
    is ``None`` only without a row: a fold with no event still has one.
    """

    index: int
    rows: int
    positives: int
    auc_pr: float | None
    brier: float | None


@dataclass(frozen=True, slots=True)
class CrossValidation:
    """The tuned model across the spatial folds."""

    #: Legacy summaries: 0.0 when no fold had an event, and the Brier only of
    #: folds with an event. Kept for parity; read the ``*_strict`` ones.
    auc_pr_mean: float
    auc_pr_std: float
    brier_mean: float
    #: The probability of each row from the model that did not see its fold.
    oof_prob: Any
    y: Any
    folds: tuple[FoldResult, ...] = ()
    #: Rows whose block is in no fold: they were counted in fold 0.
    unassigned: int = 0

    @property
    def folds_evaluated(self) -> int:
        """The folds with an AUC-PR: the denominator of :attr:`auc_pr_strict`."""
        return sum(f.auc_pr is not None for f in self.folds)

    @property
    def auc_pr_strict(self) -> float | None:
        """Mean AUC-PR of the folds that have one; ``None`` when none has."""
        values = [f.auc_pr for f in self.folds if f.auc_pr is not None]
        return float(np.mean(values)) if values else None

    @property
    def brier_strict(self) -> float | None:
        """Mean Brier of every fold with rows, those with no event included."""
        values = [f.brier for f in self.folds if f.brier is not None]
        return float(np.mean(values)) if values else None


def cross_validate(
    matrix: TrainingMatrix,
    folds: Sequence[Sequence[str]],
    params: dict[str, Any],
    *,
    seed: int = CV_SEED,
    strict: bool = False,
) -> CrossValidation:
    """Fit on all folds but one, predict that one, for each fold.

    A fold with no event gives probabilities but no AUC-PR, and no Brier in
    the legacy :attr:`CrossValidation.brier_mean`. With ``strict`` a row
    whose block is in no fold is refused (it would be validated in fold 0
    by convention), labels must be 0/1, and a row no model predicted stays
    NaN instead of 0.0.
    """
    import lightgbm as lgb
    from sklearn.metrics import brier_score_loss

    known = {b for fold in folds for b in fold}
    unassigned = sum(g not in known for g in matrix.groups)
    if strict:
        if unassigned:
            raise ValueError(f"{unassigned} rows have a block in no fold")
        check_binary(matrix.y, np.zeros(len(matrix.y)))
    idx = fold_index(matrix.groups, folds)
    oof = np.full(len(matrix.y), np.nan if strict else 0.0, dtype=float)
    aucs: list[float] = []
    briers: list[float] = []
    results: list[FoldResult] = []
    full = {**lightgbm_params(params, matrix.y, seed=seed), "metric": "average_precision"}
    for k in range(len(folds)):
        train, val = idx != k, idx == k
        if val.sum() == 0:
            results.append(FoldResult(k, 0, 0, None, None))
            continue
        model = lgb.LGBMClassifier(**full)
        model.fit(matrix.X[train], matrix.y[train])
        proba = np.asarray(model.predict_proba(matrix.X[val]))[:, 1]
        oof[val] = proba
        positives = int(matrix.y[val].sum())
        fold_auc: float | None = None
        if positives > 0:
            fold_auc = auc_pr(matrix.y[val], proba)
            aucs.append(fold_auc)
            briers.append(float(brier_score_loss(matrix.y[val], proba)))
        results.append(
            FoldResult(k, int(val.sum()), positives, fold_auc, brier(matrix.y[val], proba))
        )
    return CrossValidation(
        auc_pr_mean=float(np.mean(aucs)) if aucs else 0.0,
        auc_pr_std=float(np.std(aucs)) if aucs else 0.0,
        brier_mean=float(np.mean(briers)) if briers else 0.0,
        oof_prob=oof,
        y=matrix.y,
        folds=tuple(results),
        unassigned=unassigned,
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


@dataclass(frozen=True, slots=True)
class Calibrated:
    """An isotonic calibrator and conformal bands, each from its own rows."""

    calibrator: Any
    bands: tuple[ConformalBand, ...]
    fit_rows: int
    conformal_rows: int


def calibrate_apart(
    y_prob: Any,
    y_true: Any,
    *,
    fit: Any,
    conformal: Any,
    alphas: Sequence[float] = (0.2, 0.1, 0.05),
) -> Calibrated:
    """Fit the calibrator on the ``fit`` rows, the bands on the ``conformal`` rows.

    ``fit`` and ``conformal`` are boolean masks over the rows; they must not
    share a row and neither may be empty. Fitting the calibrator and reading
    the bands on the same out-of-fold rows makes the bands too narrow: the
    calibrator has already seen those outcomes. The coverage is then
    measured on a third set (:func:`limen_ml.metrics.band_coverage`). A raw,
    uncalibrated V1 score is not a probability and gets no band.
    """
    y, p = check_binary(y_true, y_prob)
    f = np.asarray(fit, dtype=bool)
    c = np.asarray(conformal, dtype=bool)
    if f.shape != y.shape or c.shape != y.shape:
        raise ValueError("the masks must have one entry per row")
    if (f & c).any():
        raise ValueError(f"{int((f & c).sum())} rows are both in fit and in conformal")
    if not f.any() or not c.any():
        raise ValueError("fit and conformal must each hold at least one row")
    calibrator = fit_isotonic(p[f], y[f])
    calibrated = np.clip(np.asarray(calibrator.predict(p[c]), dtype=float), 0.0, 1.0)
    return Calibrated(
        calibrator,
        tuple(conformal_bands(y[c], calibrated, alphas=alphas)),
        int(f.sum()),
        int(c.sum()),
    )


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
    "Calibrated",
    "CrossValidation",
    "FoldResult",
    "algorithm_candidates",
    "calibrate_apart",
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
