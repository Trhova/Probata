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

This recomputes the statistics from the [per-target held-out ranks](inputs/README.md): recovery, full-ranking areas, first-hit ranks, changes between procedures and uncertainty across reference draws. It runs on CPU and requires no network connection after installation. In `results/`, start with `scores.csv` for endpoint and collection results or `contrasts.csv` for paired procedure comparisons. The other outputs are `weights.csv`, `first_hits.csv`, `curves.csv.gz` and `sensitivity.csv`.

The verifier compares the computed statistics with 34 panel tables. The redraw command uses the recomputed values for Figures 1, 2, 3f–h, 4 and S1–S4, retaining the original labels and plotted depths. Figure 3a–e uses the supplied projection, density and neighbourhood tables. The plotting script writes one multipage PDF per figure in `redrawn/`. It separates collections or procedures where needed for readability. The original, typeset figures are in `figures/`.

For a quick check and redraw from the published tables alone, use `python scripts/check.py` and `python scripts/redraw.py`.

## Recompute the ranks

`scripts/search.py` produces those ranks from per-protein embeddings and the deposited sequence-search outputs, so the search itself is reproducible and not only its outcome.

| Stage | What it computes |
|---|---|
| `--stage direct` | Cosine retrieval per encoder, raw and after background whitening, pooling the best match and the mean of the best 2 to 10 matches, for all eligible references and for the restricted conditions. |
| `--stage fitted` | The group-balanced logistic readouts, raw and whitened, with regularisation selected inside the references. |
| `--stage sequence` | BLAST bit-score pooling at depths 1 to 10, the seven-alignment E-value control and released PLMSearch scores with its Pfam clan gate. |
| `--merge` | Collects the stage files into one per-target rank table. |

```sh
python scripts/search.py --deposit DEPOSIT/vectors --stage direct
python scripts/search.py --deposit DEPOSIT/vectors --stage fitted
python scripts/search.py --deposit DEPOSIT/vectors --stage sequence \
    --alignments DEPOSIT/alignments --plmsearch DEPOSIT/plmsearch
python scripts/search.py --merge
python scripts/compare_ranks.py
python scripts/analyse.py --ranks recomputed/target_ranks.csv.gz --out recomputed/results
```

Every stage runs on CPU. On twelve cores each encoder's direct stage took about three minutes and its fitted stage two to six minutes, and the sequence stage took four minutes.

`scripts/extract_embeddings.py` regenerates the embeddings from sequence with the four encoders pinned by revision or weight digest. It is the only stage that needs a GPU, and the only one a user may skip by taking the vectors from the deposit instead.

The deposit holds `vectors/` (one float32 array per encoder with 100,788 rows, plus `ids.tsv` and `bank.tsv`), `alignments/` (one file per search with the reported BLAST alignments, and the benchmark-wide E-value floor) and `plmsearch/` (the released model's scores, its reference axis and the Pfam clan table). `probata/embeddings.py` and `probata/sequence_baselines.py` document the columns of each file. The direct and sequence stages need about 4 GB of memory; the ESM-C fitted stage needs about 10 GB.

**Scope.** The repository recomputes the whitening, the direct and pooled retrieval, the fitted readouts, the grouped evaluation over 304 dependency groups and 33 searches, the sequence-baseline pooling, and every published statistic and figure that follows from them. It does not run BLAST or the PLMSearch model: those tools' outputs for this benchmark are deposited and the repository applies the published scoring and pooling rules to them. It also does not redraw the reference-count sweep's own draws, which rescore 26,400 reference subsets per procedure; `inputs/draws.csv.gz` holds their hit counts and the analysis aggregates them. Figure 3a–e uses the deposited projection, density and neighbourhood tables.

### Reproducing the published ranks

`scripts/compare_ranks.py` matches each recomputed rank against the archived rank of the same target, procedure and search, and reports agreement per rule rather than assuming it. 75,535 of 75,616 archived ranks reproduce exactly. ESM-1b, ProtT5 and PLMSearch reproduce every rank; the remaining 81 come from the archive's mixed precision, from eigenvector rounding in the whitening, and from one search whose regularisation grid is exactly tied. [The reproduction report](reports/reproduction.md) gives the comparison per rule, each discrepancy, its cause and its effect on the published statistics, which is nil except for the ProstT5 fitted readout.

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
