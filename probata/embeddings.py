"""The vector store: mean-pooled frozen embeddings for every protein the search needs.

One store is a directory holding, for each encoder, a ``float32`` array with one row per
protein, in ascending sequence-hash order, together with the shared row axis:

``ids.tsv``
    ``sequence_sha256`` and ``role``: ``background`` for the 96,244 shared background
    proteins, ``target`` for the 544 catalogue entries, ``bank`` for the 4,000 external
    fitting and validation proteins. Sorted by hash; this is the row order of every array.
``<encoder>.npy``
    the vectors, one row per ``ids.tsv`` line, ``float32``, one column per encoder width
    (1,280 for ESM-1b, 1,024 for the two T5 encoders, 2,560 for ESM-C).
``bank.tsv``
    ``sequence_sha256``, ``group_id`` and ``split`` (``train`` or ``dev``) for the bank.
    The 4,000 bank proteins form 4,000 groups of one, split 2,000 and 2,000. The
    benchmark's bank table is ``inputs/bank.tsv.gz``; the fitted stage needs it, the direct
    and sequence stages do not.

The protein's identity throughout the benchmark is the SHA-256 of its one-letter sequence as
the FASTA gives it, so a store built from the same sequence files has the same axis whatever
the sequence names were. The complete axis of 100,788 rows hashes to
``62c2d52e882f210fa2db09ef59fe64bd208322426a2518d5387889dc40bf71d2``: the SHA-256 of the
hashes joined by newlines, which ``axis_sha256`` recomputes. Without the bank the axis holds
96,788 rows and that digest differs.

Vectors are the mean over residues of the final encoder layer, reduced in float64 and stored
as float32. ``scripts/extract_embeddings.py`` writes a store from sequences on a GPU; every
stage that reads one runs on CPU.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

ROLES = ("background", "target", "bank")


def read_table(path):
    """Read a tab-separated table, transparently decompressing ``.gz``."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class VectorStore:
    """Read-only access to one store of per-protein embeddings."""

    def __init__(self, directory, bank=None):
        self.directory = Path(directory)
        rows = read_table(self.directory / "ids.tsv")
        self.ids = [r["sequence_sha256"] for r in rows]
        if self.ids != sorted(set(self.ids)):
            raise ValueError("Store rows are not in ascending sequence-hash order")
        if {r["role"] for r in rows} - set(ROLES):
            raise ValueError("Undeclared protein role in ids.tsv")
        self.position = {h: i for i, h in enumerate(self.ids)}
        self.role = {r["sequence_sha256"]: r["role"] for r in rows}
        self.background = [r["sequence_sha256"] for r in rows if r["role"] == "background"]
        self.targets = [r["sequence_sha256"] for r in rows if r["role"] == "target"]
        self.bank_ids, self.bank_group, self.bank_split = [], {}, {}
        declared = {h for h, role in self.role.items() if role == "bank"}
        for path in self._bank_candidates(bank) if declared else []:
            if not path.is_file():
                continue
            bank_rows = read_table(path)
            self.bank_ids = [r["sequence_sha256"] for r in bank_rows]
            self.bank_group = {r["sequence_sha256"]: r["group_id"] for r in bank_rows}
            self.bank_split = {r["sequence_sha256"]: r["split"] for r in bank_rows}
            break
        if self.bank_ids and set(self.bank_ids) != declared:
            raise ValueError("Bank membership differs between ids.tsv and the bank table")

    def _bank_candidates(self, bank):
        if bank is not None:
            return [Path(bank)]
        return [self.directory / "bank.tsv", self.directory / "bank.tsv.gz"]

    @property
    def encoders(self):
        return sorted(p.stem for p in self.directory.glob("*.npy"))

    @property
    def axis_sha256(self):
        """Digest of the row axis, for checking a store against the published value."""
        return hashlib.sha256("\n".join(self.ids).encode()).hexdigest()

    def matrix(self, encoder):
        path = self.directory / (encoder + ".npy")
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.dtype != np.float32 or len(matrix) != len(self.ids):
            raise ValueError("Array shape or precision differs from ids.tsv")
        return matrix

    def rows(self, encoder, hashes, matrix=None):
        matrix = self.matrix(encoder) if matrix is None else matrix
        return np.asarray(matrix[[self.position[h] for h in hashes]])

    def bank(self, encoder, matrix=None):
        """Training and validation blocks in ascending hash order, with their groups."""
        if not self.bank_ids:
            raise ValueError("The fitted stage needs bank vectors and a bank table; the "
                             "store declares no bank rows or none were found")
        train = sorted(h for h in self.bank_ids if self.bank_split[h] == "train")
        dev = sorted(h for h in self.bank_ids if self.bank_split[h] == "dev")
        matrix = self.matrix(encoder) if matrix is None else matrix
        return dict(train_ids=train, dev_ids=dev,
                    train_groups=[self.bank_group[h] for h in train],
                    train_x=self.rows(encoder, train, matrix),
                    dev_x=self.rows(encoder, dev, matrix))
