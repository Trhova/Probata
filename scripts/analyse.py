"""Recompute the paper's recovery statistics from the held-out ranks of every target."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
KEY = ["method", "rule", "condition"]
PERCENTAGES = ["recall25", "recall100", "normalized25", "full_auc"]
COUNTS = ["targets", "hits25", "hits100"]
#: Per-target ranks of the published analysis. ``--ranks`` selects a recomputed table.
ARCHIVED_RANKS = INPUTS / "target_ranks.csv.gz"


def check_inputs():
    for line in (INPUTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch for {name}")


def rank_histogram(path):
    """Collapse per-target ranks into one row per occupied rank bin of each search."""
    targets = pd.read_csv(path)
    required = set(KEY + ["endpoint", "fold", "target", "rank"])
    if not required <= set(targets.columns):
        raise ValueError(f"{path} lacks {sorted(required - set(targets.columns))}")
    if targets.duplicated(KEY + ["endpoint", "fold", "target"]).any():
        raise ValueError("More than one rank for the same target and procedure")
    counted = targets.groupby(KEY + ["endpoint", "fold", "rank"], as_index=False).size()
    return counted.rename(columns={"size": "count"})


def load_ranks(path=None):
    searches = pd.read_csv(INPUTS / "searches.csv")
    ranks = rank_histogram(path or ARCHIVED_RANKS)
    unit = ["endpoint", "fold"]
    if searches.duplicated(unit).any() or ranks.duplicated(KEY + unit + ["rank"]).any():
        raise ValueError("Duplicate search or rank bin")
    counts = ranks.groupby(KEY + unit)["count"].sum().unstack(unit)
    expected = searches.set_index(unit).targets
    if not counts.eq(expected, axis=1).all().all():
        raise ValueError("Each method must account for every target in every search")
    rows = ranks.merge(searches, on=unit, validate="many_to_one")
    rows["size"] = rows.background + rows.targets
    if (rows["count"] < 1).any() or not rows["rank"].between(0, rows["size"]).all():
        raise ValueError("Rank or multiplicity outside the search bounds")
    return searches, rows


def weights(searches):
    """Return one row per reporting scope and one column per endpoint."""
    sizes = searches.groupby("endpoint").targets.sum()
    collection = searches.drop_duplicates("endpoint").set_index("endpoint").collection
    within = pd.get_dummies(collection, dtype=float).T
    within = within.div(within.sum(axis=1), axis=0)
    w = pd.DataFrame(np.eye(len(sizes)), index=sizes.index, columns=sizes.index)
    for name in within.index.difference(w.index):
        w.loc[name] = within.loc[name]
    w.loc["mean"] = within.mean()
    w.loc["seven"] = 1 / len(sizes)
    w.loc["pooled"] = sizes / sizes.sum()
    return w


def area(rank, size):
    """Fraction of the log-depth axis after a hit. Unranked targets score zero."""
    return np.where(rank > 0, np.log(size / np.maximum(rank, 1)) / np.log(size), 0)


def endpoint_scores(searches, rows):
    per_fold = searches.assign(attainable25=searches.targets.clip(upper=25))
    totals = per_fold.groupby("endpoint")[["targets", "attainable25"]].sum()
    events = rows.assign(
        hits25=rows["count"] * rows["rank"].between(1, 25),
        hits100=rows["count"] * rows["rank"].between(1, 100),
        area=rows["count"] * area(rows["rank"], rows["size"]),
    )
    scores = events.groupby(KEY + ["endpoint"])[["hits25", "hits100", "area"]].sum()
    scores = scores.join(totals)
    scores["full_auc"] = 100 * scores.pop("area") / scores.targets
    scores["recall25"] = 100 * scores.hits25 / scores.targets
    scores["recall100"] = 100 * scores.hits100 / scores.targets
    # In the restricted-reference experiment each target has its own search.
    scores.loc[scores.index.get_level_values("condition") != "none", "attainable25"] = (
        np.nan
    )
    scores["normalized25"] = 100 * scores.hits25 / scores.attainable25
    return scores


def summarize(scores, w):
    outputs = []
    for scope, row in w.iterrows():
        selected = row[row > 0]
        part = scores.loc[
            scores.index.get_level_values("endpoint").isin(selected.index)
        ]
        totals = part[COUNTS + ["attainable25"]].groupby(KEY).sum(min_count=1)
        rates = part[PERCENTAGES].mul(selected, level="endpoint", axis=0)
        rates = rates.groupby(KEY).sum(min_count=1)
        if scope == "pooled":
            rates["normalized25"] = np.nan
        outputs.append(totals.join(rates).assign(scope=scope))
    return pd.concat(outputs).reset_index().set_index(KEY + ["scope"]).sort_index()


def curves(searches, rows, w):
    """Write a step at every observed rank. At other depths carry the last value forward."""
    sizes = searches.groupby("endpoint").targets.sum()
    events = rows.loc[rows["rank"] > 0].copy()
    outputs = []
    for scope, row in w.iterrows():
        increment = 100 * events["count"] * events.endpoint.map(row / sizes)
        step = (
            increment[increment > 0].groupby([events[k] for k in KEY + ["rank"]]).sum()
        )
        recall = step.groupby(KEY).cumsum().rename("recall")
        outputs.append(recall.reset_index().assign(scope=scope))
    return pd.concat(outputs, ignore_index=True)


def first_hits(rows):
    shared = rows.loc[rows.condition == "none"].copy()
    shared["first"] = shared["rank"].replace(0, np.inf)
    first = shared.groupby(["method", "rule", "endpoint", "fold"])["first"].min()
    return first.groupby(["method", "rule"]).agg(
        searches="size", first_at_one=lambda x: (x == 1).sum(), median_rank="median"
    )


SOURCE_RULES = {
    "A": "top1",
    "B": "top4",
    "C": "white1",
    "D": "white4",
    "A'": "top1",
    "B'": "top4",
}


def covers_draws(scores):
    """Whether the analysed ranks hold every procedure the reference sweep pairs against."""
    draws = pd.read_csv(INPUTS / "draws.csv.gz", usecols=["method", "rule"]).drop_duplicates()
    wanted = {(m, SOURCE_RULES[r], "none") for m, r in draws.itertuples(index=False, name=None)}
    # Every rule is also compared with the BLAST rule of the same pooling depth.
    wanted |= {("BLAST", rule.replace("white", "top"), "none") for _, rule, _ in wanted}
    return wanted <= set(scores.index.droplevel("scope"))


def sensitivity(searches, w, scores):
    """Match draws before taking differences or percentiles."""
    draws = pd.read_csv(INPUTS / "draws.csv.gz")
    draws["rule"] = draws.rule.map(SOURCE_RULES)
    cap = searches.targets.clip(upper=25).groupby(searches.endpoint).sum()
    draws["rate"] = 100 * draws.hits / draws.endpoint.map(cap)
    index = ["method", "rule", "n_references", "draw"]
    rates = draws.pivot(index=index, columns="endpoint", values="rate")
    if rates.isna().any().any() or not rates.columns.equals(cap.index):
        raise ValueError("Incomplete paired reference draws")
    scopes = ["PLA", "fluorescence", "bacteriocin", "resistance", "mean"]
    values = rates @ w.loc[scopes].T
    # The all-reference result is deterministic, so include it once per rule.
    full = scores.xs("none", level="condition").normalized25.unstack("scope")
    full = full.loc[values.index.droplevel(["n_references", "draw"]).unique(), scopes]
    full = full.assign(n_references="all", draw=0).set_index(
        ["n_references", "draw"], append=True
    )
    values = pd.concat([values, full])
    rows = []
    for (method, rule, n_ref), group in values.groupby(index[:-1], sort=False):
        ref = rule.replace("white", "top")
        a = group.droplevel(index[:-1])
        b = values.xs(("BLAST", ref, n_ref), level=index[:-1]).reindex(a.index)
        if b.isna().any().any() or len(a) != (1 if n_ref == "all" else 100):
            raise ValueError("Missing draws in paired comparison")
        for scope in scopes:
            row = {
                "method": method,
                "rule": rule,
                "n_references": n_ref,
                "scope": scope,
            }
            for name, result in [
                ("recovery", a[scope]),
                ("paired", a[scope] - b[scope]),
            ]:
                row[name] = result.mean()
                row[name + "_low"], row[name + "_high"] = result.quantile(
                    [0.025, 0.975]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(scores):
    """Compare like-weighted rates, with the sign always after minus before."""
    frames = []
    for name, first, last, metric in [
        ("pooling", ("top1", "none"), ("top4", "none"), "normalized25"),
        ("whitening", ("top4", "none"), ("white4", "none"), "normalized25"),
        (
            "classifier",
            ("logistic", "none"),
            ("white_logistic", "none"),
            "normalized25",
        ),
        ("reference restriction", ("top1", "random30"), ("top1", "id30"), "recall100"),
    ]:
        a, b = [
            scores.xs(k, level=["rule", "condition"])[metric] for k in (first, last)
        ]
        pair = pd.concat([a.rename("before"), b.rename("after")], axis=1).dropna()
        frames.append(
            pair.assign(comparison=name, metric=metric, change=pair.after - pair.before)
        )
    return pd.concat(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ranks",
        type=Path,
        help="per-target rank table to analyse instead of the archived one",
    )
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.ranks is None:
        check_inputs()
    searches, rows = load_ranks(args.ranks)
    w = weights(searches)
    scores = summarize(endpoint_scores(searches, rows), w)
    results = args.out
    results.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results / "scores.csv")
    contrasts(scores).to_csv(results / "contrasts.csv")
    w.to_csv(results / "weights.csv", index_label="scope")
    first_hits(rows).to_csv(results / "first_hits.csv")
    few = sensitivity(searches, w, scores) if covers_draws(scores) else pd.DataFrame()
    few.to_csv(results / "sensitivity.csv", index=False)
    curves(searches, rows, w).to_csv(
        results / "curves.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        f"Wrote {len(scores)} score rows and {len(few)} sensitivity summaries "
        f"in {results.relative_to(ROOT) if results.is_relative_to(ROOT) else results}/"
    )


if __name__ == "__main__":
    main()
