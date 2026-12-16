"""The benchmark cohort: catalogue entries, dependency groups, searches and reference sets.

The catalogue holds 544 entries with experimentally supported activities across four
collections and seven activity endpoints. Entries that share a dependency group, such as
close homologues or constructs of the same protein, are held out together. Each endpoint
is split into folds of whole dependency groups; one search holds out one fold, uses the
remaining folds of that endpoint as references, and ranks the held-out entries among the
shared background plus the held-out entries of the same fold. Seven endpoints over five
folds, with three for the smallest endpoint, give the 33 searches.

Restricted reference conditions:

``none``
    every eligible reference of the search.
``id30``
    only references below 30% global sequence identity to the target, from
    ``reference_identity.csv.gz``.
``random30``
    a uniform subset of the eligible references of the same size as ``id30`` left, drawn
    from a seed derived from the condition, the target and the sorted eligible set, so the
    control is reproducible from the archive alone.
``id40``, ``id50``
    the same identity rule at the other two ceilings.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

#: Seed prefix of the size-matched random control; changing it changes the control.
RANDOM_SEED_PREFIX = "matched_reference_size_control_v1"
CONDITIONS = ("none", "id30", "random30", "id40", "id50")
COLLECTIONS = {
    "PLA": "PLA",
    "fluorescence": "fluorescence",
    "bacteriocin": "bacteriocin",
    "beta_lactams": "resistance",
    "tetracyclines": "resistance",
    "trimethoprim": "resistance",
    "D_cycloserine": "resistance",
}


def _open(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def read_rows(path, delimiter=","):
    with _open(path) as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


@dataclass(frozen=True)
class Search:
    """One held-out search: an endpoint, a fold, its targets and its references."""

    endpoint: str
    fold: int
    targets: tuple
    references: tuple
    target_hashes: tuple
    reference_hashes: tuple

    @property
    def collection(self):
        return COLLECTIONS[self.endpoint]

    @property
    def attainable25(self):
        """Shortlist places a 25-candidate list can give this fold's targets."""
        return min(25, len(self.targets))


class Cohort:
    """Catalogue, searches and restricted reference sets, loaded from ``inputs/``."""

    def __init__(self, directory):
        directory = Path(directory)
        self.directory = directory
        self.entries = read_rows(directory / "cohort.csv")
        if len(self.entries) != len({r["product_id"] for r in self.entries}):
            raise ValueError("Duplicate catalogue entry")
        self.hash_of = {r["product_id"]: r["sequence_sha256"] for r in self.entries}
        self.product_of = {r["sequence_sha256"]: r["product_id"] for r in self.entries}
        if len(self.product_of) != len(self.hash_of):
            raise ValueError("Two catalogue entries share a sequence")
        self.group_of = {r["product_id"]: r["group_id"] for r in self.entries}
        self.endpoint_of = {r["product_id"]: r["endpoint"] for r in self.entries}
        self.fold_of = {r["product_id"]: int(r["fold"]) for r in self.entries}
        self.entries_by_product = {r["product_id"]: r for r in self.entries}
        self.searches = tuple(self._searches(json.loads((directory / "searches.json").read_text())))
        self._identity = None

    def _searches(self, declared):
        for row in sorted(declared, key=lambda r: (r["endpoint"], r["held_out_fold"])):
            targets = tuple(row["targets"])
            references = tuple(row["references"])
            if set(targets) & set(references):
                raise ValueError("A target is also a reference: " + row["search_id"])
            if {self.group_of[p] for p in targets} & {self.group_of[p] for p in references}:
                raise ValueError("A dependency group spans targets and references: " + row["search_id"])
            if {self.endpoint_of[p] for p in targets + references} != {row["endpoint"]}:
                raise ValueError("A search mixes endpoints: " + row["search_id"])
            yield Search(endpoint=row["endpoint"], fold=int(row["held_out_fold"]),
                         targets=targets, references=references,
                         target_hashes=tuple(self.hash_of[p] for p in targets),
                         reference_hashes=tuple(self.hash_of[p] for p in references))

    @property
    def identity_masks(self):
        """``(product_id, ceiling) -> set of reference product ids`` below that identity."""
        if self._identity is None:
            masks = {}
            for row in read_rows(self.directory / "reference_identity.csv.gz"):
                masks.setdefault((row["target"], row["ceiling"]), set()).add(row["reference"])
            self._identity = masks
        return self._identity

    def restricted_references(self, search, condition):
        """The references a search may use for one target under one condition."""
        if condition not in CONDITIONS:
            raise ValueError("Undeclared reference condition: " + str(condition))
        eligible = set(search.references)
        if condition == "none":
            return {p: sorted(eligible) for p in search.targets}
        if condition == "random30":
            sizes = {p: len(self.identity_masks.get((p, "id30"), set()) & eligible)
                     for p in search.targets}
            return {p: size_matched_subset(search, p, self.hash_of, sizes[p], "id30")
                    for p in search.targets}
        return {p: sorted(self.identity_masks.get((p, condition), set()) & eligible)
                for p in search.targets}

    def summary(self):
        counts = {}
        for row in self.entries:
            counts[row["endpoint"]] = counts.get(row["endpoint"], 0) + 1
        return dict(entries=len(self.entries), groups=len(set(self.group_of.values())),
                    searches=len(self.searches), endpoint_counts=counts)


def size_matched_subset(search, product, hash_of, size, matched_to):
    """A deterministic uniform subset of a search's eligible references.

    The draw depends only on the condition, the target and the sorted eligible sequence
    hashes, so it is reproducible from the archive and independent of iteration order.
    Returns product identifiers, sorted.
    """
    ordered = sorted(hash_of[p] for p in search.references)
    if not 0 <= size <= len(ordered):
        raise ValueError("Size-matched subset larger than the eligible set")
    text = (f"{RANDOM_SEED_PREFIX}:{matched_to}:{search.endpoint}:{search.fold}:{product}:"
            + ",".join(ordered))
    seed = int(hashlib.sha256(text.encode()).hexdigest(), 16)
    drawn = set(random.Random(seed).sample(ordered, size))
    product_of = {hash_of[p]: p for p in search.references}
    return sorted(product_of[h] for h in drawn)
