"""Group-balanced logistic readouts over frozen embeddings.

A readout is fitted per search. Its positives are the search's eligible references; its
zeros are 2,000 unlabelled proteins drawn from an external bank. The zeros are sampled
proxies, never tested inactivity: they carry no activity evidence either way.

Weighting gives each proxy class half the total mass and, inside a class, each dependency
group an equal share, so neither the class imbalance nor a large family decides the fit.
Features are standardised with the training rows only. The regularisation strength is
selected inside the references: each reference fold in turn is held out, a readout is
fitted on the remaining reference folds, and the held-out references are ranked against
the bank's 2,000 separate validation proteins. The objective is the mean over dependency
groups of the mean negative log rank of their validation references. An exact tie is won
by the stronger regularisation. The outer held-out targets never enter the fit or the
selection.

The whitened variant applies the background whitening to the same vectors before
standardisation; it does not rescale proteins to unit length.
"""

from __future__ import annotations

import warnings

import numpy as np

#: Inverse regularisation strengths searched inside the references.
LOGISTIC_GRID = (0.001, 0.01, 0.1, 1.0)
#: Fixed solver seed; the published fits use one seed.
SEED = 17


def group_balanced_weights(labels, groups):
    """Equal total mass per proxy class, then equal mass per dependency group."""
    y = np.asarray(labels, dtype=np.int8)
    g = np.asarray(groups, dtype=str)
    if set(np.unique(y)) != {0, 1} or len(g) != len(y):
        raise ValueError("Both proxy classes and one group per row are required")
    w = np.zeros(len(y), dtype=np.float64)
    for cls in (0, 1):
        membership = np.flatnonzero(y == cls)
        keys, inverse, counts = np.unique(g[membership], return_inverse=True, return_counts=True)
        w[membership] = 0.5 / (len(keys) * counts[inverse])
    return w * len(y)


def standardized(train, weights):
    """Fit the training-only mean and scale and return the scaled training rows."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaled = scaler.fit_transform(np.asarray(train, dtype=np.float64), sample_weight=weights)
    return scaled, scaler


def fit_logistic(x, y, groups, regularization, seed=SEED):
    """Fit one weighted logistic readout and report its convergence."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    weight = group_balanced_weights(y, groups)
    model = LogisticRegression(C=float(regularization), solver="lbfgs", max_iter=1000,
                               tol=1e-4, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y, sample_weight=weight)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, dict(converged=converged, iterations=int(np.max(np.atleast_1d(model.n_iter_))))


def _training_rows(positive_hashes, positive_groups, features, bank):
    ids = list(positive_hashes) + list(bank["train_ids"])
    x = np.concatenate((np.asarray(features(positive_hashes), dtype=np.float64),
                        np.asarray(bank["train_x"], dtype=np.float64)))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite training vector")
    y = np.asarray([1] * len(positive_hashes) + [0] * len(bank["train_ids"]), dtype=np.int8)
    groups = np.asarray(["positive:" + positive_groups[h] for h in positive_hashes]
                        + ["unknown:" + g for g in bank["train_groups"]])
    return ids, x, y, groups


def select_regularization(reference_folds, groups_of, features, bank, grid=LOGISTIC_GRID):
    """Choose the regularisation by ranking held-out references against the bank's dev split.

    ``reference_folds`` maps a fold number to its reference sequence hashes. Every fold is
    held out in turn; folds without references are skipped.
    """
    dev_x = np.asarray(bank["dev_x"], dtype=np.float64)
    dev_ids = list(bank["dev_ids"])
    records = []
    for regularization in grid:
        objective = []
        for fold in sorted(reference_folds):
            validation = sorted(reference_folds[fold])
            training = sorted(h for other, rows in reference_folds.items() if other != fold
                              for h in rows)
            if not training:
                raise ValueError("An inner fold has no training reference")
            if not validation:
                continue
            _, x, y, group_labels = _training_rows(training, groups_of, features, bank)
            scaled, scaler = standardized(x, group_balanced_weights(y, group_labels))
            model, diagnostics = fit_logistic(scaled, y, group_labels, regularization)
            if not diagnostics["converged"]:
                raise RuntimeError("Inner logistic readout did not converge")
            candidate_x = np.concatenate((dev_x, np.asarray(features(validation), dtype=np.float64)))
            scores = model.decision_function(scaler.transform(candidate_x))
            candidates = dev_ids + validation
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]))
            rank = {candidates[i]: position for position, i in enumerate(order, 1)}
            by_group = {}
            for h in validation:
                by_group.setdefault(groups_of[h], []).append(-float(np.log(rank[h])))
            objective.extend(float(np.mean(v)) for v in by_group.values())
        if not objective:
            raise ValueError("No validation reference in any inner fold")
        records.append(dict(regularization=float(regularization),
                            mean_negative_log_rank=float(np.mean(objective)),
                            validation_groups=len(objective)))
    winner = min(records, key=lambda r: (-r["mean_negative_log_rank"], r["regularization"]))
    return winner, records


def fit_readout(positive_hashes, groups_of, features, bank, regularization):
    """Fit the outer readout and return a weight vector and offset for raw features.

    The returned ``weight`` reproduces the model's decision function up to an additive
    constant, which cannot change a ranking, so candidates can be scored with one matrix
    product instead of a standardisation pass.
    """
    positives = sorted(positive_hashes)
    _, x, y, group_labels = _training_rows(positives, groups_of, features, bank)
    scaled, scaler = standardized(x, group_balanced_weights(y, group_labels))
    model, diagnostics = fit_logistic(scaled, y, group_labels, regularization)
    weight = model.coef_[0] / scaler.scale_
    offset = float(model.intercept_[0] - (model.coef_[0] * scaler.mean_ / scaler.scale_).sum())
    probe = x[:: max(1, len(x) // 32)]
    exact = model.decision_function(scaler.transform(probe))
    compact = probe @ weight + offset
    residual = float(np.max(np.abs(exact - compact)))
    return dict(weight=weight, offset=offset, regularization=float(regularization),
                residual=residual, positives=len(positives), **diagnostics)
