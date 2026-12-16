"""The embedding deposit: mean-pooled frozen vectors for every protein the search needs.

One deposit directory holds, for each encoder, a ``float32`` array with one row per
protein, in ascending sequence-hash order, together with the shared axis:

``ids.tsv``
    ``sequence_sha256`` and ``role``: ``background`` for the 96,244 shared background
    proteins, ``target`` for the 544 catalogue entries, ``bank`` for the 4,000 external
    fitting and validation proteins.
``bank.tsv``
    ``sequence_sha256``, ``group_id`` and ``split`` (``train`` or ``dev``) for the bank.
``<encoder>.npy``
    the vectors, one row per ``ids.tsv`` line.
``manifest.json``
    encoder identifiers, pinned model revisions, widths, and the size and SHA-256 of every
    file of the deposit. It sits beside the vectors or one level up, beside the alignment
    and PLMSearch archives, and ``verify`` checks the files it finds.

Vectors are the mean over residues of the final encoder layer, reduced in float64 and
stored as float32. ``scripts/extract_embeddings.py`` regenerates them from sequences on a
GPU; the deposit lets every downstream stage run on CPU.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROLES = ("background", "target", "bank")


def file_sha256(path, block=8 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Deposit:
    """Read-only access to one staged deposit."""

    def __init__(self, directory):
        self.directory = Path(directory)
        with (self.directory / "ids.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.ids = [r["sequence_sha256"] for r in rows]
        if self.ids != sorted(set(self.ids)):
            raise ValueError("Deposit rows are not in ascending sequence-hash order")
        if {r["role"] for r in rows} - set(ROLES):
            raise ValueError("Undeclared protein role in the deposit")
        self.position = {h: i for i, h in enumerate(self.ids)}
        self.role = {r["sequence_sha256"]: r["role"] for r in rows}
        self.background = [r["sequence_sha256"] for r in rows if r["role"] == "background"]
        self.targets = [r["sequence_sha256"] for r in rows if r["role"] == "target"]
        with (self.directory / "bank.tsv").open() as handle:
            bank = list(csv.DictReader(handle, delimiter="\t"))
        self.bank_ids = [r["sequence_sha256"] for r in bank]
        self.bank_group = {r["sequence_sha256"]: r["group_id"] for r in bank}
        self.bank_split = {r["sequence_sha256"]: r["split"] for r in bank}
        if set(self.bank_ids) != {h for h, role in self.role.items() if role == "bank"}:
            raise ValueError("Bank membership differs between ids.tsv and bank.tsv")
        # The manifest describes the whole deposit, so it sits either beside the vectors
        # or one level up, beside the alignment and PLMSearch archives.
        self.manifest, self.manifest_root = {}, self.directory
        for root in (self.directory, self.directory.parent):
            if (root / "manifest.json").is_file():
                self.manifest = json.loads((root / "manifest.json").read_text())
                self.manifest_root = root
                break

    @property
    def encoders(self):
        return sorted(p.stem for p in self.directory.glob("*.npy"))

    def matrix(self, encoder):
        path = self.directory / (encoder + ".npy")
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.dtype != np.float32 or len(matrix) != len(self.ids):
            raise ValueError("Deposit array shape or precision differs from ids.tsv")
        return matrix

    def rows(self, encoder, hashes, matrix=None):
        matrix = self.matrix(encoder) if matrix is None else matrix
        return np.asarray(matrix[[self.position[h] for h in hashes]])

    def bank(self, encoder, matrix=None):
        """Training and validation blocks in ascending hash order, with their groups."""
        train = sorted(h for h in self.bank_ids if self.bank_split[h] == "train")
        dev = sorted(h for h in self.bank_ids if self.bank_split[h] == "dev")
        matrix = self.matrix(encoder) if matrix is None else matrix
        return dict(train_ids=train, dev_ids=dev,
                    train_groups=[self.bank_group[h] for h in train],
                    train_x=self.rows(encoder, train, matrix),
                    dev_x=self.rows(encoder, dev, matrix))

    def verify(self):
        """Check the digest of every manifest file that is present.

        Returns the names checked. A deposit without a manifest, or one holding only the
        vectors, passes on the files it has; a file whose bytes differ is an error.
        """
        checked = []
        for name, entry in self.manifest.get("files", {}).items():
            path = self.manifest_root / name
            if not path.is_file():
                continue
            expected = entry["sha256"] if isinstance(entry, dict) else entry
            if file_sha256(path) != expected:
                raise ValueError("Deposit file digest differs: " + name)
            checked.append(name)
        return checked
