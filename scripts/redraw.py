"""Redraw individual panels from published or independently recomputed values."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from check import check, read, root, short

plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "font.size": 9,
        "pdf.fonttype": 42,
    }
)
output = root / "redrawn"
output.mkdir(exist_ok=True)


def page(title):
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    ax.set_title(title, pad=14)
    ax.grid(axis="y", color="#e4eaee")
    ax.set_axisbelow(True)
    return fig, ax


def save(pdf, fig, ax):
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def chart(pdf, key, title, df, kind="bar"):
    fig, ax = page(f"{key}   {title}")
    df.plot(kind=kind, ax=ax, rot=15 if kind == "bar" else 0, legend=False)
    ax.axhline(0, color="#87929e", lw=0.6)
    save(pdf, fig, ax)


def curves(pdf, key):
    fig, ax = page(f"{key}   Full recovery")
    for (name, method, rule), g in read(key).groupby(
        ["Series", "Method", "Scoring rule"]
    ):
        ax.step(
            g.iloc[:, 3],
            g.iloc[:, 4],
            where="post",
            label=f"{short(method)} · {rule}",
            linestyle="--" if rule == "logistic" else "-",
        )
    ax.set(
        xscale="log", xlabel="Candidates retained", ylabel="Recall (%)", ylim=(0, 101)
    )
    save(pdf, fig, ax)


def workflow(pdf):
    chart(pdf, "F1a", "Benchmark composition", read("F1a").set_index("Endpoint"))
    d = read("F1b")
    fig, ax = page("F1b   Fluorescence folds")
    for fold, g in d.groupby("Displayed fold"):
        left = 0
        for row in g.values:
            ax.barh(
                fold,
                row[4],
                left=left,
                color="#178476" if row[3] == "Target" else "#d3dfe9",
                edgecolor="white",
            )
            left += row[4]
    ax.set(xlabel="Proteins (held-out fold in green)", ylabel="Fold")
    save(pdf, fig, ax)
    d = read("F1c_2")
    fig, ax = page("F1c   Fluorescence shortlist · fold 5")
    ax.bar(d.iloc[:, 0], d.iloc[:, 1], color="#178476")
    ax.set(xlabel="Rank", ylabel="Held-out target", yticks=[0, 1])
    save(pdf, fig, ax)


def retrieval(pdf):
    for k in "abc":
        curves(pdf, "F2" + k)
    for k in ["F2d", "F2e"]:
        d = read(k)
        bars = d[d.Mark == "Bar"].pivot(
            index="Method", columns="Displayed scope", values=d.columns[-1]
        )
        fig, ax = page(k + "   Normalized recovery@25 (%)")
        bars.plot.bar(ax=ax, rot=15, legend=False)
        for rects, scope in zip(ax.containers, bars.columns):
            for rect, model in zip(rects, bars.index):
                points = d[
                    (d.Method == model)
                    & (d.Mark == "Point")
                    & (d["Displayed scope"] == scope)
                ]
                for v in points.iloc[:, -1]:
                    ax.plot(rect.get_x() + rect.get_width() / 2, v, "ko", ms=3)
        save(pdf, fig, ax)
    for scope, g in read("F2f").groupby("Scope"):
        chart(
            pdf,
            "F2f",
            scope + " · normalized recovery@25 (%)",
            g.pivot(index="Scores pooled", columns="Method", values=g.columns[-1]),
            "line",
        )


def geometry(pdf):
    for key in ["F3a", "F3b", "F3c"]:
        for state, g in read(key).groupby("state"):
            fig, ax = page(key + "   " + state)
            bounds = read(key + ("_3" if key == "F3a" else "_2"))
            x0, x1, y0, y1 = bounds[bounds.state == state].iloc[0, 2:]
            if key == "F3b":
                for label, h in g.groupby("series"):
                    ax.fill_between(
                        h.cosine_similarity,
                        h.relative_fill_height,
                        color=h.fill_colour.iloc[0],
                        alpha=0.7,
                        label=label,
                    )
                ax.set(xlabel="Cosine similarity", ylabel="Relative density")
            else:
                ax.scatter(
                    g.iloc[:, 2],
                    g.iloc[:, 3],
                    c=g.display_colour,
                    s=3,
                    alpha=0.6,
                    rasterized=True,
                )
                ax.set(xlabel=g.columns[2], ylabel=g.columns[3])
            ax.set(xlim=(x0, x1), ylim=(y0, y1))
            save(pdf, fig, ax)
    for key, field in [("F3d", "Space or contrast"), ("F3e", "Collection")]:
        fig, ax = page(
            key
            + "   Same-endpoint neighbours"
            + (" (%)" if key == "F3d" else " · change (percentage points)")
        )
        for i, (label, g) in enumerate(read(key).groupby(field)):
            ax.errorbar(
                [j + 0.1 * i for j in range(len(g))],
                g.Estimate,
                yerr=[g.Estimate - g["95% lower"], g["95% upper"] - g.Estimate],
                fmt="o",
                label=label,
            )
        ax.set_xticks(range(len(g)), g.Encoder)
        save(pdf, fig, ax)
    for m, g in read("F3f").groupby("Method"):
        chart(
            pdf,
            "F3f",
            m + " · normalized recovery@25 (%)",
            g.pivot(index="Scores pooled", columns="Space", values=g.columns[-1]),
            "line",
        )
    chart(
        pdf,
        "F3g",
        "Whitening gain at four matches (percentage points)",
        read("F3g").pivot(
            index="Encoder", columns="Collection", values="Change (points)"
        ),
    )
    d = read("F3h")
    chart(
        pdf,
        "F3h",
        "Normalized recovery@25 (%)",
        d.pivot(index="Rule", columns="Method", values=d.columns[-1]),
    )


def distance(pdf):
    chart(
        pdf,
        "F4a",
        "Targets in the first 100",
        read("F4a").pivot(
            index="Method", columns="Reference set", values="Targets recovered"
        ),
    )
    for key in ["F4b", "F4c"]:
        for name, g in read(key).groupby("Collection"):
            chart(
                pdf,
                key,
                name + " · recall (%)",
                g.pivot(
                    index="Method",
                    columns="Reference set",
                    values="Ordinary recall (%)",
                ),
            )
    for depth, g in read("F4d").groupby("Depth"):
        chart(
            pdf,
            "F4d",
            f"Targets in the first {depth}",
            g.pivot(index="Method", columns="Rule", values="Targets recovered"),
        )


def few(pdf):
    for key in ["S1a", "S1b", "S1c"]:
        for (name, scope), g in read(key).groupby(["Comparison", "Scope"]):
            fig, ax = page(f"{key}   {name} · {scope}")
            for m, h in g.groupby("Method"):
                (line,) = ax.plot(h.iloc[:, 4], h.iloc[:, 5], label=m)
                ax.fill_between(
                    h.iloc[:, 4],
                    h.iloc[:, 6],
                    h.iloc[:, 7],
                    color=line.get_color(),
                    alpha=0.1,
                )
            ax.set(xlabel="References available", ylabel=g.columns[5])
            save(pdf, fig, ax)


def full(pdf, prefix):
    for k in "ab":
        curves(pdf, prefix + k)
    if prefix == "S2":
        chart(
            pdf,
            "S2c",
            "Full-ranking area",
            read("S2c").pivot(
                index="Procedure", columns="Scope", values="Full-ranking AUC"
            ).sort_values("seven"),
            "barh",
        )
        return
    for letter in "cd":
        for (comparison, scope), g in read(prefix + letter).groupby(
            ["Comparison", "Scope"]
        ):
            metric = "Full-ranking area"
            if letter == "c":
                metric = "Recall@25 (%)" if prefix == "S4" else "Recovery@25 (%)"
            fig, ax = page(f"{prefix + letter}   {scope} · {comparison}")
            ax.hlines(g.Method, g.Before, g.After, color="#a3afbf")
            ax.scatter(
                g.Before,
                g.Method,
                label="Before",
                facecolors="white",
                edgecolors="#15718a",
            )
            ax.scatter(g.After, g.Method, label="After", marker="D", color="#15718a")
            ax.set(xlabel=metric)
            save(pdf, fig, ax)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recomputed", action="store_true",
                        help="Use verified statistical results from scripts/analyse.py")
    if parser.parse_args().recomputed:
        from check import frames
        from verify_analysis import rebuild_panels

        frames.update(rebuild_panels())
    check()
    for prefix, draw in zip(
        ["F1", "F2", "F3", "F4", "S1", "S2", "S3", "S4"],
        [workflow, retrieval, geometry, distance, few, full, full, full],
    ):
        with PdfPages(output / f"{prefix}.pdf") as pdf:
            if draw is full:
                draw(pdf, prefix)
            else:
                draw(pdf)
        print(prefix, flush=True)
