"""Cross-check recomputed statistics against the publication's panel tables."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from analyse import KEY, RESULTS, ROOT, SOURCE_RULES, check_inputs, load_ranks

SCOPE = {
    "Fluorescence": "fluorescence",
    "Bacteriocins": "bacteriocin",
    "Antibiotic resistance": "resistance",
    "Four-collection mean": "mean",
    "All 544 targets": "pooled",
}
MODEL = {"ESM-1b": "ESM-1b_650M", "ESM-C": "ESM-C_6B", "ProtT5": "ProtT5_XL_encoder"}


def rebuild_panels():
    """Use the published labels and depth grids with newly computed values."""
    check_inputs()
    scores = pd.read_csv(RESULTS / "scores.csv").set_index(KEY + ["scope"])
    few = pd.read_csv(RESULTS / "sensitivity.csv").set_index(
        ["method", "rule", "n_references", "scope"]
    )
    counts = Counter()
    panels = {}
    replacements = defaultdict(list)

    def table(name):
        panels[name] = pd.read_csv(ROOT / "data" / f"{name}.csv", dtype=str)
        return panels[name].itertuples(index=False, name=None)

    def check(panel, observed, expected):
        np.testing.assert_allclose(
            observed,
            np.asarray(expected, float),
            rtol=0,
            atol=1e-8,
            err_msg=f"Recomputed statistic differs in {panel}",
        )
        counts[panel] += np.size(observed)
        if panel in panels:
            replacements[panel].append(np.atleast_1d(observed))

    def score(method, rule, scope="mean", condition="none"):
        method = MODEL.get(method, method)
        if rule.startswith("bitscore/"):
            rule = rule.split("/")[1]
        if method == "ProstT5" or condition != "none":
            rule = rule.replace("raw/", "").replace("w1.0_s0/top", "white")
        return scores.loc[(method, rule, condition, SCOPE.get(scope, scope))]

    searches, ranks = load_ranks()
    for ep, *values in table("F1a"):
        part = searches.loc[searches.endpoint == ep]
        check("F1a", [part.targets.sum(), part.groups.sum(), len(part)], values)
    fp = searches.loc[searches.endpoint == "fluorescence"].set_index("fold")
    total = fp.targets.sum()
    for _, source, partition, _, *values in table("F1b"):
        targets = fp.loc[int(source), "targets"]
        check(
            "F1b",
            [fp.loc[int(partition) - 1, "targets"], total - targets, targets],
            values,
        )
    example = ranks.query(
        "endpoint == 'fluorescence' and fold == 4 and method == 'BLAST' and rule == 'top1' "
        "and condition == 'none'"
    ).set_index("rank")["count"]
    for rank, value in table("F1c_2"):
        check("F1c_2", example.get(int(rank), 0), value)
    n = fp.loc[4, "targets"]
    bg = fp.loc[4, "background"]
    recovered = example.reindex(range(1, 26), fill_value=0).sum()
    for (_, value), actual in zip(
        table("F1c"), [total - n, bg, n, bg + n, 25, recovered], strict=True
    ):
        check("F1c", actual, value)

    for panel in ("F2d", "F2e"):
        for m, r, _, _, scope, value in table(panel):
            check(panel, score(m, r, scope).normalized25, value)
    for m, scope, k, value in table("F2f"):
        check("F2f", score(m, f"top{k}", scope).normalized25, value)
    for m, space, k, value in table("F3f"):
        rule = "white" if space == "Whitened" else "top"
        check("F3f", score(m, rule + k).normalized25, value)
    for m, scope, *values in table("F3g"):
        a, b = [score(m, r, scope).normalized25 for r in ["top4", "white4"]]
        check("F3g", [a, b, b - a], values)
    for m, r, value in table("F3h"):
        check("F3h", score(m, r).normalized25, value)

    for m, cond, hits, n in table("F4a"):
        s = score(m, "top1", "pooled", cond)
        check("F4a", [s.hits100, s.targets], [hits, n])
    for panel in ("F4b", "F4c"):
        for m, scope, cond, depth, value in table(panel):
            check(panel, score(m, "top1", scope, cond)["recall" + depth], value)
    for m, r, depth, hits, n in table("F4d"):
        s = score(m, r, "pooled", "id30")
        check("F4d", [s["hits" + depth], s.targets], [hits, n])

    for panel in ("S1a", "S1b", "S1c"):
        field = "paired" if panel == "S1b" else "recovery"
        for _, r, m, scope, n, *values in table(panel):
            s = few.loc[(m, SOURCE_RULES[r], n, scope)]
            check(panel, [s[field], s[field + "_low"], s[field + "_high"]], values)

    for m, r, value in table("S2b_2"):
        check("S2b_2", score(m, r, "seven").full_auc, value)
    for label, scope, value in table("S2c"):
        m, _, style = label.partition(" · ")
        r = "logistic" if style == "logistic" else "top1"
        check("S2c", score(m, r, scope).full_auc, value)
    for panel, scope, cond in [("S3b_2", "mean", "none"), ("S4b_2", "pooled", "id30")]:
        for _, m, r, value in table(panel):
            check(panel, score(m, r, scope, cond).full_auc, value)
    for panel, metric in [
        ("S3c", "normalized25"),
        ("S3d", "full_auc"),
        ("S4c", "recall25"),
        ("S4d", "full_auc"),
    ]:
        for _, m, scope, r1, c1, r2, c2, *values in table(panel):
            a, b = score(m, r1, scope, c1)[metric], score(m, r2, scope, c2)[metric]
            check(panel, [a, b, b - a], values)

    curves = pd.read_csv(RESULTS / "curves.csv.gz").groupby(KEY + ["scope"])
    for panel, scope in [
        ("F2a", "mean"),
        ("F2b", "PLA"),
        ("F2c", "fluorescence"),
        ("S2a", "seven"),
        ("S2b", "seven"),
        ("S3a", "mean"),
        ("S3b", "mean"),
        ("S4a", "pooled"),
        ("S4b", "pooled"),
    ]:
        condition = "id30" if panel.startswith("S4") else "none"
        points = pd.read_csv(ROOT / "data" / f"{panel}.csv")
        for (m, r), series in points.groupby(["Method", "Scoring rule"]):
            curve = curves.get_group((m, r, condition, scope))
            idx = np.searchsorted(
                curve["rank"], series["Candidates retained"], side="right"
            )
            observed = np.r_[0, curve.recall][idx]
            check(panel, observed, series["Cumulative recall (%)"])
            points.loc[series.index, "Cumulative recall (%)"] = observed
        panels[panel] = points

    for panel, rows in replacements.items():
        frame = panels[panel]
        values = np.stack(rows)
        if len(values) != len(frame):
            raise ValueError(f"Incomplete panel {panel}")
        for column, vector in zip(
            frame.columns[-values.shape[1] :], values.T, strict=True
        ):
            frame[column] = vector
        # Restore numbers in design columns, e.g. shortlist depth and displayed rank.
        for column in frame.select_dtypes(include="object"):
            if pd.to_numeric(frame[column], errors="coerce").notna().all():
                frame[column] = pd.to_numeric(frame[column])
    print(f"Matched {sum(counts.values()):,} values in {len(counts)} panel tables.")
    return panels


if __name__ == "__main__":
    rebuild_panels()
