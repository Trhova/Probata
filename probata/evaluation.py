"""Grouped evaluation: one held-out search at a time, against the shared background.

Each search ranks its held-out targets among the 96,244 shared background proteins plus
the other held-out targets of the same fold. Nothing from the held-out fold reaches a
transform, a readout or a selection: the whitening is fitted on the background alone, the
readouts on the references and the external bank, and the regularisation inside the
references.

``run_embedding_search`` produces, per encoder, the direct rules ``top1``-``top10`` in the
raw space and ``white1``-``white10`` after whitening, for the unrestricted reference set,
and depths one and four for each restricted condition. The paper displays depths one to
eight. ``run_fitted_search`` produces the ``logistic`` and ``white_logistic`` readouts.
``run_sequence_search`` produces the BLAST depths, the E-value control and PLMSearch.

Every function yields rank records with the shared schema
``method, rule, condition, endpoint, fold, target, rank``, where ``rank`` is ``0`` for an
unranked target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .classifiers import LOGISTIC_GRID, fit_readout, select_regularization
from .retrieval import MAX_POOL, cosine_matrix, pool_top, rank_of_targets
from .sequence_baselines import (BITSCORE_DEPTHS, EVALUE_DEPTH, PLMSearchArchive,
                                 alignment_matrices, pool_bitscores, pool_evalues)
from .whitening import background_statistics, unit_rows, whiten_rows

RESTRICTED_DEPTHS = (1, 4)


def _records(method, rule, condition, search, ranks):
    for product, rank in zip(search.targets, ranks):
        yield dict(method=method, rule=rule, condition=condition, endpoint=search.endpoint,
                   fold=search.fold, target=product, rank=int(rank))


def candidate_axis(deposit, search):
    """Candidate hashes and the positions of the held-out targets within them."""
    hashes = list(deposit.background) + list(search.target_hashes)
    positions = list(range(len(deposit.background), len(hashes)))
    return np.asarray(hashes), positions


def space_matrices(deposit, encoder, matrix=None):
    """Unit-length raw and whitened rows for the background and the catalogue."""
    matrix = deposit.matrix(encoder) if matrix is None else matrix
    background = deposit.rows(encoder, deposit.background, matrix)
    mu, projection = background_statistics(background)
    catalogue = deposit.rows(encoder, deposit.targets, matrix)
    return {
        "raw": (unit_rows(background), unit_rows(catalogue)),
        "white": (whiten_rows(background, mu, projection),
                  whiten_rows(catalogue, mu, projection)),
    }, (mu, projection)


def run_embedding_search(deposit, cohort, encoder, conditions=("none", "id30", "random30"),
                         depths=tuple(range(1, MAX_POOL + 1))):
    """Direct retrieval for one encoder over every search and reference condition.

    Candidate-by-catalogue similarities are computed once per space; each search selects
    the columns of its own references and the rows of its own candidate population.
    """
    spaces, _ = space_matrices(deposit, encoder)
    catalogue_position = {h: i for i, h in enumerate(deposit.targets)}
    n_background = len(deposit.background)
    for prefix, (background, catalogue) in (("top", spaces["raw"]), ("white", spaces["white"])):
        # One catalogue-by-candidate score matrix per space; a search selects its own
        # reference rows and candidate columns from it.
        similarity = np.concatenate((cosine_matrix(catalogue, background),
                                     cosine_matrix(catalogue, catalogue)), axis=1)
        for search in cohort.searches:
            hashes, positions = candidate_axis(deposit, search)
            columns = np.r_[np.arange(n_background),
                            n_background + np.array([catalogue_position[h]
                                                     for h in search.target_hashes])]
            block = np.ascontiguousarray(
                similarity[[catalogue_position[h] for h in search.reference_hashes]][:, columns])
            reference_row = {p: i for i, p in enumerate(search.references)}
            for condition in conditions:
                allowed = cohort.restricted_references(search, condition)
                selected = {p: [reference_row[r] for r in allowed[p]] for p in search.targets}
                shared = next(iter(selected.values()))
                uniform = all(rows == shared for rows in selected.values())
                for k in (depths if condition == "none" else RESTRICTED_DEPTHS):
                    if uniform:
                        ranks = ([0] * len(positions) if not shared
                                 else rank_of_targets(pool_top(block[shared], k), hashes,
                                                      positions))
                    else:
                        ranks = []
                        for product, position in zip(search.targets, positions):
                            rows = selected[product]
                            if not rows:
                                ranks.append(0)
                                continue
                            ranks.extend(rank_of_targets(pool_top(block[rows], k), hashes,
                                                         [position]))
                    yield from _records(encoder, f"{prefix}{k}", condition, search, ranks)
            del block
        del similarity


def run_fitted_search(deposit, cohort, encoder, grid=LOGISTIC_GRID):
    """Group-balanced logistic readouts, raw and after whitening."""
    matrix = deposit.matrix(encoder)
    background = deposit.rows(encoder, deposit.background, matrix)
    catalogue = deposit.rows(encoder, deposit.targets, matrix)
    mu, projection = background_statistics(background)
    bank = deposit.bank(encoder, matrix)
    catalogue_position = {h: i for i, h in enumerate(deposit.targets)}
    groups_of = {cohort.hash_of[p]: cohort.group_of[p] for p in cohort.group_of}

    def transformed(block, name):
        if name == "logistic":
            return np.asarray(block, dtype=np.float64)
        return (np.asarray(block, dtype=np.float64) - mu) @ projection

    for rule in ("logistic", "white_logistic"):
        catalogue_x = transformed(catalogue, rule)
        background_x = transformed(background, rule)
        fitting_bank = dict(bank, train_x=transformed(bank["train_x"], rule),
                            dev_x=transformed(bank["dev_x"], rule))

        def features(hashes, catalogue_x=catalogue_x):
            return catalogue_x[[catalogue_position[h] for h in hashes]]

        for search in cohort.searches:
            folds = {}
            for product in search.references:
                folds.setdefault(cohort.fold_of[product], []).append(cohort.hash_of[product])
            winner, _ = select_regularization(folds, groups_of, features, fitting_bank, grid)
            readout = fit_readout(list(search.reference_hashes), groups_of, features,
                                  fitting_bank, winner["regularization"])
            hashes, positions = candidate_axis(deposit, search)
            scores = np.concatenate((
                background_x @ readout["weight"],
                features(search.target_hashes) @ readout["weight"])) + readout["offset"]
            ranks = rank_of_targets(scores, hashes, positions)
            yield from _records(encoder, rule, "none", search, ranks)


def run_sequence_search(archive, deposit, cohort, evalue_floor,
                        conditions=("none", "id30", "random30"), plmsearch=None):
    """BLAST depth pooling, the E-value control and released PLMSearch scores."""
    archive = Path(archive)
    released = None
    if plmsearch is not None:
        column = [h for h in deposit.ids if deposit.role[h] in {"background", "target"}]
        released = PLMSearchArchive(plmsearch, column)
    for search in cohort.searches:
        directory = archive / f"{search.endpoint}_fold{search.fold}"
        hashes, positions = candidate_axis(deposit, search)
        bitscore, evalue = alignment_matrices(directory / "alignments.tsv.gz",
                                              search.reference_hashes, hashes)
        gated = (released.returned(search.reference_hashes, hashes)[0]
                 if released is not None else None)
        reference_row = {p: i for i, p in enumerate(search.references)}
        for condition in conditions:
            allowed = cohort.restricted_references(search, condition)
            selected = {p: [reference_row[r] for r in allowed[p]] for p in search.targets}
            shared = next(iter(selected.values()))
            uniform = all(rows == shared for rows in selected.values())

            def ranked(matrix, pool, rows_of=selected, shared=shared, uniform=uniform,
                       floor=None):
                if uniform:
                    if not shared:
                        return [0] * len(positions)
                    return rank_of_targets(pool(matrix[shared]), hashes, positions, floor)
                ranks = []
                for product, position in zip(search.targets, positions):
                    rows = rows_of[product]
                    if not rows:
                        ranks.append(0)
                        continue
                    ranks.extend(rank_of_targets(pool(matrix[rows]), hashes, [position], floor))
                return ranks

            for depth in (BITSCORE_DEPTHS if condition == "none" else RESTRICTED_DEPTHS):
                yield from _records("BLAST", f"top{depth}", condition, search,
                                    ranked(bitscore, lambda m, k=depth: pool_bitscores(m, k),
                                           floor=0.0))
            if gated is not None:
                yield from _records("PLMSearch", "top1", condition, search,
                                    ranked(gated, lambda m: m.max(axis=0)))
        scores = pool_evalues(evalue, evalue_floor, EVALUE_DEPTH)
        yield from _records("BLAST", f"evalue{EVALUE_DEPTH}", "none", search,
                            rank_of_targets(scores, hashes, positions))
