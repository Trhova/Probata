"""Audit published panel totals, weighting and cross-panel comparisons."""

from pathlib import Path
import pandas as pd
import numpy as np
from numpy.testing import assert_allclose as close

root = Path(__file__).resolve().parents[1]
data = root / "data"
frames = {}
for rec in pd.read_csv(data / "index.csv").itertuples():
    table = pd.read_csv(data / rec.file)
    assert len(table) == rec.rows and not table.isna().all(axis=1).any(), rec.file
    frames[Path(rec.file).stem] = table


def read(key):
    return frames[key]


def short(name):
    return name.split("_")[0]


def check():
    close(read("F1a").iloc[:, 1:].sum(), [544, 304, 33])
    for _, g in read("F1b").groupby("Displayed fold"):
        close(g["Partition size"].sum(), 158)
        close(g.iloc[0, -2:].astype(float).sum(), 158)
    close(read("F1c_2").iloc[:, 1].sum(), read("F1c").iloc[-1, 1])
    for key, df in frames.items():
        if "Cumulative recall (%)" in df:
            for _, g in df.groupby(["Series", "Method", "Scoring rule"]):
                assert g.iloc[:, 3].is_monotonic_increasing, key
                assert (g.iloc[:, 4].diff().dropna() >= -1e-8).all(), key
                assert g.iloc[:, 4].between(0, 100.000001).all(), key
        if key in ["S3c", "S3d", "S4c", "S4d"]:
            close(df.After - df.Before, df.Change, atol=1e-8)
            if key.startswith("S3"):
                for _, g in df.groupby(["Comparison", "Method"]):
                    close(g.iloc[:4, 7:9].mean(), g.iloc[-1, 7:9].astype(float))
    for key in ["F2d", "F2e"]:
        df = read(key)
        for _, g in df.groupby(["Method", "Displayed scope"]):
            if len(g) > 1:
                close(g.iloc[0, -1], g.iloc[1:, -1].mean())
    for _, g in read("F2f").groupby(["Method", "Scores pooled"]):
        close(g.iloc[:4, -1].mean(), g.iloc[-1, -1])
    for name, count in [("F3a", 8544), ("F3c", 6544)]:
        close(read(name).groupby("state").size(), [count, count])
    assert read("F3b").relative_fill_height.dropna().ge(0).all()
    for key in ["F3d", "F3e"]:
        x = read(key)
        assert x.Estimate.between(x["95% lower"], x["95% upper"]).all()
    h = read("F3h").set_index(["Method", "Rule"]).iloc[:, 0]
    f = read("F3f").set_index(["Method", "Space", "Scores pooled"]).iloc[:, 0]
    close(h["BLAST", "top7"], read("S3c").iloc[4].After)
    for model, g in read("F3g").groupby("Encoder"):
        close(g.iloc[:, 3] - g.iloc[:, 2], g.iloc[:, 4])
        for col, rule, space in [(2, "top4", "Raw"), (3, "white4", "Whitened")]:
            close(g.iloc[:4, col].mean(), g.iloc[-1, col])
            close(g.iloc[-1, col], h[model, rule])
            close(g.iloc[-1, col], f[model, space, 4])
    counts = {(short(m), rule, k): n for m, rule, k, n, total in read("F4d").values}
    for model, ref, n, total in read("F4a").values:
        if ref == "id30":
            close(n, counts[short(model), "top1", 100])
    for key, k in [("F4b", 25), ("F4c", 100)]:
        x = read(key)
        assert x.Depth.eq(k).all() and x.iloc[:, -1].between(0, 100).all()
    for k in ["S1a", "S1b", "S1c"]:
        x = read(k)
        assert x.iloc[:, 5].between(x.iloc[:, 6] - 1e-8, x.iloc[:, 7] + 1e-8).all(), k
    for _, g in read("S1a").groupby(["Comparison", "Number of references"]):
        comp, _, _, _, n = g.iloc[0, :5]
        paired = read("S1b")
        for m, v in zip(g.Method, g.iloc[:, 5]):
            if m != "BLAST":
                row = paired[
                    (paired.Comparison == comp)
                    & (paired.Method == m)
                    & (paired.iloc[:, 4] == n)
                ]
                close(v - g[g.Method == "BLAST"].iloc[0, 5], row.iloc[0, 5])
    for comparison, model, scope, *values in read("S4c").values:
        if scope == "All 544 targets":
            rule = "white4" if comparison == "whitened" else "top4"
            close(values[-2] * 5.44, counts[short(model), rule, 25])
    # Curves share one plotting grid. Exact areas normalize by each search size.
    for prefix in ["S2", "S3", "S4"]:
        a = read(prefix + "a")
        for (series, model), g in a.groupby(["Series", "Method"]):
            lx = np.log(g.iloc[:, 3].to_numpy())
            area = np.diff(lx) @ g.iloc[:-1, 4] / lx[-1]
            if prefix == "S2":
                t = read("S2c")
                expected = t[(t.Procedure == series) & (t.Scope == "seven")].iloc[0, 2]
            else:
                t = read(prefix + "d")
                rows = t[
                    (t.Method == short(model))
                    & (t.Scope.isin(["All 544 targets", "Four-collection mean"]))
                ]
                if prefix == "S3" and model == "BLAST":
                    # S3a uses four matches. S3c and S3d compare best-match to seven.
                    continue
                expected = rows[rows["After rule"] == series].iloc[0].After
                if prefix == "S4":
                    hits = g[g.iloc[:, 3] <= 25].iloc[-1, 4] * 5.44
                    close(
                        hits,
                        counts[
                            short(model),
                            "white4" if series.startswith("w") else "top4",
                            25,
                        ],
                    )
            close(area, expected, atol=0.01)
        for _, g in read(prefix + "b").groupby(["Method", "Scoring rule"]):
            match = a[
                (a.Method == g.Method.iloc[0])
                & (a["Scoring rule"] == g["Scoring rule"].iloc[0])
            ]
            if len(match):
                close(g.iloc[:, 3:], match.iloc[:, 3:])
    for name in ["F2b", "F2c"]:
        for series, g in read(name).groupby("Series"):
            t = read("S2c")
            scope = "PLA" if name == "F2b" else "fluorescence"
            expected = t[(t.Procedure == series) & (t.Scope == scope)].iloc[0, 2]
            lx = np.log(g.iloc[:, 3].to_numpy())
            close(np.diff(lx) @ g.iloc[:-1, 4] / lx[-1], expected, atol=0.01)
    print(
        f"{len(frames)} tables checked. Panel totals and cross-panel comparisons passed."
    )


if __name__ == "__main__":
    check()
