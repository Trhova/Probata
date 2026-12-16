"""Sequence-search baselines: BLAST bit scores, the E-value control and PLMSearch.

Both baselines read the raw output of the search tool and apply the published pooling and
ranking rules to it; neither tool runs here. ``docs/recomputing_ranks.md`` gives the exact
invocations that produce these files. One alignment directory holds one file per search:

``<endpoint>_fold<n>/alignments.tsv.gz``
    ``reference``, ``candidate``, ``evalue``, ``bitscore`` for every reported BLAST
    alignment between an eligible reference and a candidate, best alignment per pair.

The released PLMSearch model scores every catalogue reference against every candidate; its
outputs live in one shared directory instead of one file per search:

``plmsearch/scores.npy``
    float64, one row per catalogue reference and one column per candidate, in the row order
    of ``references.tsv.gz`` and the column order of the store's background and target
    rows.
``plmsearch/references.tsv.gz``
    the sequence hash of each row.
``plmsearch/clans.tsv.gz``
    ``sequence_sha256`` and the comma-separated Pfam clans of each protein, a family
    without a clan standing for itself.

Pooling rules:

bit scores
    the single best bit score over the eligible references, or the mean of the
    ``min(k, n)`` best with an unreported pair contributing zero. The paper reports depth
    one and depth seven for BLAST, with depth four as the matched comparison against the
    four-match embedding rule. A candidate with no reported alignment to any eligible
    reference is unranked.
E-value control
    the mean of the seven highest ``-log10(E)`` values, dividing by seven whether or not
    seven alignments were reported, with an exact zero replaced by the smallest nonzero
    E-value anywhere in the benchmark. Candidates with no reported alignment stay
    unranked, so the control measures depth pooling on a different score, not a different
    candidate set.
PLMSearch
    the highest returned score over the eligible references. Each reference returns the
    candidates sharing one of its Pfam clans, or every candidate when no candidate shares
    a clan with it or exactly one does and scores at least ``FALLBACK_SCORE``. A candidate
    no eligible reference returns is unranked.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

#: Bit-score depths the archive holds. The paper reports one, four and seven.
BITSCORE_DEPTHS = tuple(range(1, 11))
#: Number of alignments the E-value control averages.
EVALUE_DEPTH = 7
#: A lone clan member scoring at least this much makes PLMSearch return every candidate.
FALLBACK_SCORE = 0.999


def _rows(path):
    with gzip.open(Path(path), "rt") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def alignment_matrices(path, references, candidates):
    """Return ``(bitscore, evalue)`` matrices of shape ``(references, candidates)``.

    Unreported pairs are zero in the bit-score matrix and ``inf`` in the E-value matrix.
    """
    reference_index = {h: i for i, h in enumerate(references)}
    candidate_index = {h: i for i, h in enumerate(candidates)}
    bitscore = np.zeros((len(references), len(candidates)), dtype=np.float64)
    evalue = np.full((len(references), len(candidates)), np.inf, dtype=np.float64)
    for row in _rows(path):
        i = reference_index.get(row["reference"])
        j = candidate_index.get(row["candidate"])
        if i is None or j is None:
            continue
        bitscore[i, j] = max(bitscore[i, j], float(row["bitscore"]))
        evalue[i, j] = min(evalue[i, j], float(row["evalue"]))
    return bitscore, evalue


def pool_bitscores(matrix, k):
    """Mean of the ``min(k, n)`` best bit scores; depth one keeps unreported pairs absent."""
    if k == 1:
        best = matrix.max(axis=0)
        return np.where(best > 0, best, -np.inf)
    n = len(matrix)
    m = min(k, n)
    top = np.partition(matrix, n - m, axis=0)[n - m:] if n > m else matrix.copy()
    top = np.sort(top, axis=0)
    total = top[0].copy()
    for row in range(1, m):
        total += top[row]
    return total / m


def pool_evalues(matrix, floor, depth=EVALUE_DEPTH):
    """Mean of the ``depth`` highest reported ``-log10(E)``, always dividing by ``depth``.

    Only reported alignments enter the pool: a candidate with fewer than ``depth`` of them
    contributes nothing for the missing places, which is not the same as scoring them zero.
    """
    if not floor > 0:
        raise ValueError("The E-value floor must be a positive number")
    reported = np.isfinite(matrix)
    transformed = np.where(reported, -np.log10(np.where(matrix > 0, matrix, floor)), -np.inf)
    ordered = -np.sort(-transformed, axis=0)[:depth]
    scores = np.where(np.isfinite(ordered), ordered, 0.0).sum(axis=0) / depth
    return np.where(reported.any(axis=0), scores, -np.inf)


def smallest_nonzero_evalue(paths):
    """The smallest nonzero E-value reported anywhere, shared by every search."""
    floor = np.inf
    for path in paths:
        for row in _rows(path):
            value = float(row["evalue"])
            if 0 < value < floor:
                floor = value
    if not np.isfinite(floor):
        raise ValueError("No nonzero E-value in the alignment archive")
    return floor


class PLMSearchArchive:
    """Released PLMSearch scores with the model's own Pfam clan gate.

    ``column`` fixes the candidate axis of ``scores.npy``: the store's background and
    target rows in ascending sequence-hash order. ``returned`` applies the clan gate for
    one search and leaves every pair the model does not return at ``-inf``.
    """

    def __init__(self, directory, column):
        directory = Path(directory)
        self.directory = directory
        self.column = {h: i for i, h in enumerate(column)}
        self.references = [row["sequence_sha256"]
                           for row in _rows(directory / "references.tsv.gz")]
        self.row = {h: i for i, h in enumerate(self.references)}
        self.clans = {row["sequence_sha256"]: frozenset(row["clans"].split(",")) - {""}
                      for row in _rows(directory / "clans.tsv.gz")}
        self.scores = np.load(directory / "scores.npy", mmap_mode="r", allow_pickle=False)
        if self.scores.shape != (len(self.references), len(self.column)):
            raise ValueError("PLMSearch score matrix does not match its axes")

    def returned(self, references, candidates):
        """``(references, candidates)`` gated scores; pairs the model withholds are ``-inf``."""
        index = [self.column[h] for h in candidates]
        members = {}
        for position, candidate in enumerate(candidates):
            for clan in self.clans.get(candidate, ()):
                members.setdefault(clan, []).append(position)
        out = np.full((len(references), len(candidates)), -np.inf, dtype=np.float64)
        gate = []
        for i, reference in enumerate(references):
            row = np.asarray(self.scores[self.row[reference]])[index]
            selected = sorted({position for clan in self.clans.get(reference, ())
                               for position in members.get(clan, ())})
            fallback = (not selected
                        or (len(selected) == 1 and row[selected[0]] >= FALLBACK_SCORE))
            if fallback:
                out[i] = row
            else:
                out[i, selected] = row[selected]
            gate.append(dict(reference=reference, eligible=len(selected),
                             returned=len(candidates) if fallback else len(selected),
                             fallback=fallback))
        return out, gate
