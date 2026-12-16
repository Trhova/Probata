"""Background whitening of frozen embeddings.

The transform uses the unlabelled background only. ``background_statistics`` returns the
background mean and a projection ``P`` such that ``(x - mu) @ P`` has an identity
covariance on the background. ``P`` is formed from the eigendecomposition of the
background covariance, so it equals the inverse square root of that covariance composed
with a rotation. Cosine similarity is invariant to the rotation, which is why the
asymmetric form is kept: it costs one matrix product less than the symmetric
``V diag(lambda^-1/2) V'``.

Regularisation: the eigenvalues are floored at ``1e-12`` times the largest eigenvalue and
may be shifted by ``shrinkage`` times their mean. The published configuration is
``power=1.0, shrinkage=0.0`` (the ``w1.0_s0`` setting of the transform grid), which applies
the plain inverse square root to the floored spectrum.

Accumulation follows the published estimator: the mean is summed in float64 over blocks of
8,192 rows and stored as float32, the covariance is accumulated in float64 from
float32-centred blocks, and the projection is stored as float32. The rows are centred
against the float32 mean, as in the original, so the two steps are not interchangeable
with a single float64 pass.
"""

from __future__ import annotations

import numpy as np

BLOCK = 8192
EIGENVALUE_FLOOR = 1e-12


def background_statistics(background, power=1.0, shrinkage=0.0, block=BLOCK):
    """Return ``(mu, P)`` fitted on the background rows alone."""
    matrix = background
    n = len(matrix)
    if n < 2 or matrix.ndim != 2:
        raise ValueError("The background statistic needs a two-dimensional block of rows")
    width = matrix.shape[1]
    total = np.zeros(width, dtype=np.float64)
    for start in range(0, n, block):
        total += np.asarray(matrix[start:min(start + block, n)]).sum(0, dtype=np.float64)
    mu = (total / n).astype(np.float32)
    covariance = np.zeros((width, width), dtype=np.float64)
    for start in range(0, n, block):
        centred = (np.asarray(matrix[start:min(start + block, n)]) - mu).astype(np.float64)
        covariance += centred.T @ centred
    eigenvalues, basis = np.linalg.eigh(covariance / n)
    eigenvalues = np.maximum(eigenvalues, EIGENVALUE_FLOOR * eigenvalues[-1])
    shifted = eigenvalues + shrinkage * eigenvalues.mean()
    return mu, (basis * shifted ** (-power / 2)).astype(np.float32)


def unit_rows(matrix, block=BLOCK):
    """Scale each row to unit length in float64, one block at a time.

    Raw-space cosines are computed from float64-normalised rows. Rounding the unit vectors
    to float32 first would perturb the similarity by about ``1e-7``, which is larger than
    the gap between adjacent candidates in the crowded raw space of some encoders.
    """
    out = np.empty(np.shape(matrix), dtype=np.float64)
    for start in range(0, len(out), block):
        stop = min(start + block, len(out))
        rows = np.asarray(matrix[start:stop], dtype=np.float64)
        out[start:stop] = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return out


def whiten_rows(matrix, mu, projection, block=BLOCK):
    """Centre, project and scale to unit length, one block at a time.

    The projection and the normalisation run in float32, as in the published transform.
    The whitened space spreads candidates far enough apart that this costs no rank.
    """
    out = np.empty((len(matrix), projection.shape[1]), dtype=np.float32)
    for start in range(0, len(out), block):
        stop = min(start + block, len(out))
        rows = (np.asarray(matrix[start:stop], dtype=np.float32) - mu) @ projection
        out[start:stop] = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return out
