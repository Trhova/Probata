"""Compare recomputed held-out ranks with the archived ranks of the published analysis.

Every cell the recomputation covers is matched target by target against
``inputs/target_ranks.csv.gz``. The report gives, per method and rule, how many targets
agree exactly, how many differ, and how far. Agreement is reported, never assumed: a
reimplementation that silently differs is worse than none.

    python scripts/compare_ranks.py [recomputed/target_ranks.csv.gz]
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["method", "rule", "condition", "endpoint", "fold", "target"]


def load(path):
    frame = pd.read_csv(path)
    missing = set(KEY + ["rank"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}")
    if frame.duplicated(KEY).any():
        raise ValueError(f"{path} has more than one rank for the same target and procedure")
    return frame.set_index(KEY)["rank"]


def compare(recomputed, archived):
    pair = pd.concat([archived.rename("archived"), recomputed.rename("recomputed")],
                     axis=1, join="inner")
    if pair.empty:
        raise ValueError("No procedure is present in both rank tables")
    pair["agrees"] = pair.archived == pair.recomputed
    pair["shift"] = (pair.recomputed - pair.archived).abs()
    # A shortlist decision changes only when a target crosses a reported depth.
    for depth in (25, 100):
        pair[f"hit{depth}"] = (pair.archived.between(1, depth)
                               != pair.recomputed.between(1, depth))
    grouped = pair.groupby(level=["method", "rule", "condition"])
    report = grouped.agg(
        targets=("agrees", "size"),
        exact=("agrees", "sum"),
        largest_shift=("shift", "max"),
        changed_at_25=("hit25", "sum"),
        changed_at_100=("hit100", "sum"),
    )
    report["exact_percent"] = 100 * report.exact / report.targets
    return pair, report.sort_index()


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "recomputed/target_ranks.csv.gz"
    recomputed = load(path)
    archived = load(ROOT / "inputs/target_ranks.csv.gz")
    pair, report = compare(recomputed, archived)
    uncovered = archived.index.difference(recomputed.index)
    pd.set_option("display.width", 160, "display.max_rows", 400)
    print(report.to_string(float_format=lambda v: f"{v:.4f}"))
    total, exact = len(pair), int(pair.agrees.sum())
    print(f"\n{exact} of {total} archived target ranks reproduced exactly "
          f"({100 * exact / total:.4f}%).")
    if exact != total:
        differing = pair.loc[~pair.agrees]
        print(f"{len(differing)} differ; largest shift {int(differing['shift'].max())} ranks; "
              f"{int(pair.hit25.sum())} cross depth 25 and {int(pair.hit100.sum())} depth 100.")
        print(differing.sort_values("shift", ascending=False).head(25).to_string())
    if len(uncovered):
        names = uncovered.to_frame(index=False)[["method", "rule", "condition"]].drop_duplicates()
        print(f"\n{len(uncovered)} archived ranks in {len(names)} procedures are not "
              f"recomputed here:")
        print(names.to_string(index=False))
    extra = recomputed.index.difference(archived.index)
    if len(extra):
        names = extra.to_frame(index=False)[["method", "rule", "condition"]].drop_duplicates()
        print(f"\n{len(extra)} recomputed ranks in {len(names)} procedures have no archived "
              f"counterpart:")
        print(names.to_string(index=False))
    return 0 if exact == total else 1


if __name__ == "__main__":
    sys.exit(main())
