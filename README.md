# Probata

**Benchmarking protein language models for protein retrieval using experimentally supported activities**

Given a few proteins with a known activity, how many more can a search recover among the first 25 candidates? Probata links 544 sequences to experimental evidence across four collections and seven activity endpoints. Related sequences and constructs were held out together in 33 searches against 96,244 background proteins.

We compared BLAST, PLMSearch and four protein language models. Averaging several reference matches improved both alignment and embedding searches. After whitening and averaging four matches, ESM-C reached 71.7% mean normalized recovery at 25, compared with 57.7% for BLAST averaging seven matches. These percentages measure recovery of known targets. Experimental hit rates remain unknown.

## Explore the paper

| Figure | What it shows |
|---|---|
| [1](figures/F1.pdf) | Evidence, grouped splits and a worked example |
| [2](figures/F2.pdf) | Recovery curves, direct search, classifiers and pooling |
| [3](figures/F3.pdf) | Whitening, neighbourhoods and scoring procedures |
| [4](figures/F4.pdf) | Searches without close references |
| [S1](figures/S1.pdf) | How recovery varies with the number of references |
| [S2](figures/S2.pdf) · [S3](figures/S3.pdf) · [S4](figures/S4.pdf) | Performance across the full ranking |

[Browse the panel index](data/index.csv) or start with [the whitening comparison](data/F3g.csv). Each file contains one panel or part of a panel. For example, F3g gives recovery before and after whitening at the same pooling depth. The last column is the difference in percentage points.

## Where the data lives

| Where | What |
|---|---|
| [Zenodo](https://doi.org/10.5281/zenodo.25186455) | the benchmark itself: catalogue and background sequences, dependency groups, folds and the 33 search definitions |
| [`inputs/`](inputs/README.md) | the same cohort and searches keyed by sequence hash, the per-target held-out ranks behind every published number, the reference-identity table and the reference-count draws |
| [`data/`](data/index.csv) | one table per figure panel, as plotted |
| `figures/` | the typeset figures |
| `recomputed/` | the ranks recomputed from the embeddings, and the statistics that follow from them |
| `redrawn/` | the figures as `scripts/redraw.py --recomputed` draws them |

## Reproduce the analysis

Use Python 3.12 from the repository root. The tested environment used Python 3.12.3, NumPy 2.5.3, pandas 2.3.3, scikit-learn 1.8.0 and Matplotlib 3.11.2.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/analyse.py
python scripts/verify_analysis.py
python scripts/redraw.py --recomputed
```

This recomputes every published statistic from the [per-target held-out ranks](inputs/README.md): recovery, full-ranking areas, first-hit ranks, changes between procedures and uncertainty across reference draws. It runs on CPU and needs no network connection after installation. In `results/`, start with `scores.csv` for endpoint and collection results or `contrasts.csv` for paired procedure comparisons. The other outputs are `weights.csv`, `first_hits.csv`, `curves.csv.gz` and `sensitivity.csv`.

The verifier compares the computed statistics against 34 panel tables. The redraw command uses the recomputed values for Figures 1, 2, 3f–h, 4 and S1–S4, retaining the original labels and plotted depths, and writes one multipage PDF per figure in `redrawn/`. Figure 3a–e is drawn from the projection, density and neighbourhood tables in `data/`. For a check and a redraw from the published panel tables alone, use `python scripts/check.py` and `python scripts/redraw.py`.

## Reproduce the search

The ranks the analysis reads are themselves reproducible. `scripts/search.py` recomputes them from per-protein embeddings and from the output of BLAST and PLMSearch: the background whitening, cosine retrieval pooled over one to ten reference matches, the group-balanced logistic readouts, the BLAST and PLMSearch pooling rules, and the grouped evaluation of 33 searches over 304 dependency groups. `scripts/extract_embeddings.py` produces the embeddings with the four encoders pinned by revision or weight digest; it is the only stage that needs a GPU.

[Recomputing the ranks from sequence](docs/recomputing_ranks.md) describes the whole path: what the benchmark release provides, how to extract the embeddings, how to run BLAST and PLMSearch so their output matches what the pooling expects, and how to run and merge the stages. `scripts/compare_ranks.py` then reports, per procedure, how the recomputed ranks compare with the archived ones.

One result is not recomputed from sequence: the reference-count sweep behind Figure S1 rescores 26,400 reference subsets per procedure, and `inputs/draws.csv.gz` supplies its hit counts for the analysis to aggregate.

## Reading the results

- **F2 and F3** use equal collection weights for normalized recovery. The four antibiotic selections share one collection weight. The fluorescence shortlists can hold 89 of 158 targets.
- **F3d–e** measure neighbours among catalogue entries only. These are group-weighted comparisons.
- **F4** ranks each target separately. The labels `none`, `random30` and `id30` denote all eligible references, a random subset matched in size, and references below 30% global sequence identity.
- **S2** averages seven endpoints. **S3** averages four collections. S3a uses four matches for BLAST, while S3c–d compare one with seven. **S4** gives each of the 544 targets equal weight in the overall summaries. The resistance column in S4c–d gives each of the four drug endpoints equal weight. Area summaries use each search’s own size, so integrating displayed curves on their common grid can differ slightly.

## How to cite Probata

- **Paper** — Vaaben TH and Sommer MOA. *Probata: benchmarking protein language models for protein retrieval using experimentally supported activities*.
- **Dataset** — Vaaben TH and Sommer MOA. *Probata: a benchmark for activity-directed protein retrieval*. Version 1.0.0. Zenodo (2026). [10.5281/zenodo.25186455](https://doi.org/10.5281/zenodo.25186455). The concept DOI [10.5281/zenodo.25186454](https://doi.org/10.5281/zenodo.25186454) always resolves to the latest version.
- **Analysis and plotting code** — Cite [Probata analysis and figure scripts](CITATION.cff) and include the commit you used.

The [MIT licence](LICENSE) covers the code. The authors’ data curation is licensed under CC BY 4.0. Third-party material retains its original terms.
