"""Recompute the held-out ranks from embeddings and deposited alignment scores.

The stages are independent and write one file each under ``--out``:

``direct``
    per encoder, raw and whitened reference retrieval at pooling depths one to eight for
    the unrestricted reference set, and depths one and four for the restricted conditions.
``fitted``
    per encoder, the group-balanced logistic readout and its whitened counterpart.
``sequence``
    BLAST bit-score depths, the E-value control and released PLMSearch scores, read from
    the deposited alignment archive.

``--merge`` collects whatever stage files exist into ``target_ranks.csv.gz``, the input the
statistics layer reads. Every stage runs on CPU. The direct and fitted stages need the
embedding deposit; the sequence stage needs the alignment archive instead.

    python scripts/search.py --deposit DEPOSIT --stage direct --encoder ESM-C_6B
    python scripts/search.py --deposit DEPOSIT --stage fitted
    python scripts/search.py --deposit DEPOSIT --stage sequence --alignments ARCHIVE \
        --plmsearch ARCHIVE/plmsearch
    python scripts/search.py --merge
"""

import argparse
import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probata.cohort import Cohort  # noqa: E402
from probata.embeddings import Deposit  # noqa: E402
from probata.evaluation import (run_embedding_search, run_fitted_search,  # noqa: E402
                                run_sequence_search)
from probata.sequence_baselines import smallest_nonzero_evalue  # noqa: E402

FIELDS = ("method", "rule", "condition", "endpoint", "fold", "target", "rank")


def write_ranks(path, records):
    rows = sorted(records, key=lambda r: tuple(str(r[f]) for f in FIELDS[:-1]))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(FIELDS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out:
        out.write(buffer.getvalue().encode())
    return len(rows)


def read_ranks(path):
    with gzip.open(path, "rt") as handle:
        return list(csv.DictReader(handle))


def shown(path):
    """Report a path relative to the repository when it sits inside it."""
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deposit", type=Path, help="staged embedding deposit")
    parser.add_argument("--alignments", type=Path, help="deposited BLAST alignment archive")
    parser.add_argument("--plmsearch", type=Path, help="deposited PLMSearch score archive")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "recomputed")
    parser.add_argument("--stage", choices=["direct", "fitted", "sequence"])
    parser.add_argument("--encoder", action="append", default=None)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--conditions", default="none,id30,random30")
    args = parser.parse_args()

    cohort = Cohort(args.inputs)
    conditions = tuple(args.conditions.split(","))
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage in {"direct", "fitted"}:
        if args.deposit is None:
            parser.error("--deposit is required for the direct and fitted stages")
        deposit = Deposit(args.deposit)
        deposit.verify()
        encoders = args.encoder or deposit.encoders
        for encoder in encoders:
            started = time.monotonic()
            if args.stage == "direct":
                records = run_embedding_search(deposit, cohort, encoder, conditions)
            else:
                records = run_fitted_search(deposit, cohort, encoder)
            path = args.out / f"{args.stage}_{encoder}.csv.gz"
            count = write_ranks(path, records)
            print(f"{encoder}: {count} {args.stage} ranks in {time.monotonic() - started:.0f}s "
                  f"-> {shown(path)}")

    if args.stage == "sequence":
        if args.alignments is None or args.deposit is None:
            parser.error("--alignments and --deposit are required for the sequence stage")
        deposit = Deposit(args.deposit)
        archive = args.alignments
        floor_file = archive / "evalue_floor.json"
        if floor_file.exists():
            floor = json.loads(floor_file.read_text())["smallest_nonzero_evalue"]
        else:
            floor = smallest_nonzero_evalue(
                archive / f"{s.endpoint}_fold{s.fold}" / "alignments.tsv.gz"
                for s in cohort.searches)
        started = time.monotonic()
        count = write_ranks(args.out / "sequence.csv.gz",
                            run_sequence_search(archive, deposit, cohort, floor, conditions,
                                                args.plmsearch))
        print(f"sequence baselines: {count} ranks, E-value floor {floor:g}, "
              f"{'with' if args.plmsearch else 'without'} PLMSearch, "
              f"{time.monotonic() - started:.0f}s")

    if args.merge:
        merged = []
        for path in sorted(args.out.glob("*.csv.gz")):
            if path.name == "target_ranks.csv.gz":
                continue
            merged.extend(read_ranks(path))
        if not merged:
            parser.error("No stage files to merge")
        count = write_ranks(args.out / "target_ranks.csv.gz", merged)
        print(f"merged {count} ranks into {shown(args.out / 'target_ranks.csv.gz')}")


if __name__ == "__main__":
    main()
