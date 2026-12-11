"""The machine learning of Limen: train, calibrate, monitor and serve hazard models.

- :mod:`limen_ml.matrix`: training samples into an ordered matrix;
- :mod:`limen_ml.folds`: spatial blocks for cross-validation;
- :mod:`limen_ml.train`: tuning, cross-validation, comparison of algorithms,
  calibration and the final fit (the ``train`` extra);
- :mod:`limen_ml.metrics`: AUC-PR, operating points, conformal bands;
- :mod:`limen_ml.optimize`: constrained search over a typed space, with grid,
  random, TPE and NSGA-II samplers compared at the same budget;
- :mod:`limen_ml.fidelity`: successive halving over nested calibration subsets,
  with budget accounting and stop reasons, compared with full and random;
- :mod:`limen_ml.warmstart`: warm starts from comparable past campaigns, with
  leakage guards, a NO-GO below enough history, and cold vs warm at the same
  budget;
- :mod:`limen_ml.analogues`: past rows like today's with strict availability and no
  same-episode answer, non-causal explanations, comparison at equal load;
- :mod:`limen_ml.drift`: drift of features and predictions, and when to retrain;
- :mod:`limen_ml.rainfall_cnn`: a small network over a week of rain (the ``dl``
  and ``serve`` extras).

No database, no tracking server, no feature schema: the application brings
its samples and its schema, and logs what it wants. A model never decides an
alert: the official warning is the criticality bulletin of the Civil
Protection Department.
"""

from importlib.metadata import version

__version__ = version("limen-ml")

__all__ = ["__version__"]
