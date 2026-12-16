"""Direct retrieval: candidate scores from reference similarities, and held-out ranks.

A search scores every candidate against the references of its endpoint. Score matrices
have one row per reference and one column per candidate, so selecting a restricted
reference set is a contiguous row selection. ``pool_top`` combines the ``min(k, n)``
highest reference scores of a candidate into one score: ``k = 1`` is the single best
match, larger ``k`` the mean of that many best matches. The summation runs over the
selected values in ascending order, which fixes the rounding of the mean and makes the
score reproducible independently of how the matrix was built.

Ranks count candidates with a strictly higher score, then candidates with the same score
and a lower sequence hash. A target whose score is not finite, or does not exceed the
rule's floor, is unranked and counts as a miss. The floor exists for bit-score pooling,
where an unreported alignment contributes zero.
"""

from __future__ import annotations

import numpy as np

#: Deepest pool the archives hold. The paper displays depths one to eight.
MAX_POOL = 10


def cosine_matrix(references, candidates, block=8192):
    """Cosine similarities in float64 between unit-length rows, references by candidates."""
    left = np.asarray(references, dtype=np.float64)
    out = np.empty((len(left), len(candidates)), dtype=np.float64)
    for start in range(0, len(candidates), block):
        stop = min(start + block, len(candidates))
        out[:, start:stop] = left @ np.asarray(candidates[start:stop], dtype=np.float64).T
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite similarity")
    return out


def pool_top(matrix, k):
    """Per candidate column, the mean of its ``min(k, references)`` highest scores."""
    if matrix.ndim != 2 or not len(matrix):
        raise ValueError("Pooling needs at least one reference row")
    n = len(matrix)
    if k < 1:
        raise ValueError("Pooling depth starts at one")
    if k == 1:
        return matrix.max(axis=0)
    m = min(k, n)
    top = np.partition(matrix, n - m, axis=0)[n - m:] if n > m else matrix.copy()
    top = np.sort(top, axis=0)
    total = top[0].copy()
    for row in range(1, m):
        total += top[row]
    return total / m


def rank_of_targets(scores, hashes, positions, floor=None):
    """Rank each target position among all scored candidates, ties by ascending hash.

    ``scores`` and ``hashes`` cover the whole candidate population in the same order.
    Returns one rank per entry of ``positions``; ``0`` marks an unranked target.
    """
    scores = np.asarray(scores)
    hashes = np.asarray(hashes)
    if scores.shape != hashes.shape:
        raise ValueError("One hash per candidate score")
    ranks = []
    for position in positions:
        value = scores[position]
        if not np.isfinite(value) or (floor is not None and value <= floor):
            ranks.append(0)
            continue
        same = scores == value
        ranks.append(1 + int(np.count_nonzero(scores > value))
                     + int(np.count_nonzero(hashes[same] < hashes[position])))
    return ranks
