# Recomputing the statistics

The inputs are counts from the held-out evaluations of [Probata v1.0.0](https://doi.org/10.5281/zenodo.25186455). They precede aggregation into endpoint rates, uncertainty intervals, curves and figure panels. No input contains sequences, target identifiers or model weights. All computations run on CPU.

## Inputs

| File | Unit | Contents |
|---|---|---|
| `searches.csv` | 33 held-out folds | Endpoint, collection, zero-based fold, numbers of targets, dependency groups and background entries. |
| `ranks.csv.gz` | One occupied rank bin per procedure, reference condition and fold | 68,419 rows. Each of the 133 procedure and condition combinations accounts for 544 targets. Rank 1 is the best match. Zero denotes an unranked target. Count is the multiplicity at this rank. |
| `draws.csv.gz` | One endpoint and paired draw per procedure and reference count | 100,800 counts of hits in the first 25 positions, summed over that endpoint's folds. Each of the eight reference counts has 100 draws for each of 18 procedures across seven endpoints. |
| `SHA256SUMS` | One digest per file | Checked automatically at the start of the analysis. |

Rank bins were counted from the original held-out target ranks, retaining the assignments to folds. The rank export was checked against the endpoint rank histograms for the main and supplementary comparisons. Whitened classifier ranks were archived separately and checked against the published recovery values. The reference sensitivity inputs are the hit totals from the paired reference subsampling runs. All 810 combinations of procedure, sample size and reporting scope reproduce the original mean, interval and paired comparison within 10⁻⁸ percentage points.

## Metrics

Each fold has N candidates, comprising the background and the fold's held-out targets. The ordinary endpoint recall at depth k is the number of targets with ranks 1 through k divided by the number of targets. For normalized recovery at 25 the denominator is the sum of min(25, fold size) across that endpoint's folds. For fluorescence it is 89. In the restricted-reference experiment each target has its own search, so normalized recovery is left blank.

The full-ranking area is the mean contribution over all targets, expressed as a percentage. A target ranked r contributes log(N/r) / log(N). An unranked target contributes zero. Each contribution uses its own fold size. The curves are cumulative step functions saved at observed ranks. At a depth before the first hit the value is zero. At other depths take the value at the last rank at or below that depth.

The weights in `results/weights.csv` apply to endpoint percentages. The four antibiotic endpoints share one quarter of the four-collection mean. The seven-endpoint mean gives all endpoints equal weight. The pooled result gives all targets equal weight. Counts in `scores.csv` are sums, so dividing counts cannot reproduce a collection-weighted percentage.

## Procedure labels

- `top1` through `top8` denote the number of reference scores combined. `white` denotes whitening. `logistic` and `white_logistic` identify the fitted classifiers.
- `raw/top1`, `raw/top4` and their `w1.0_s0/` counterparts preserve the separate supplementary rank archive's precision and tie conventions. The panel checker selects the appropriate version for each comparison.
- `none`, `random30` and `id30` denote the original references, size-matched random reference sets and restricted reference sets, respectively.
- In the sensitivity table, the source codes A and B denote the original one- and four-match procedures, C and D their whitened counterparts. A′ and B′ identify the corresponding BLAST comparisons. Differences are computed on the same draw before averaging or taking the 2.5th and 97.5th percentiles. The all-reference row is calculated from the rank bins once.

## Scope

The analysis starts after scoring. It does not construct the catalogue, run alignments, calculate embeddings, fit models, select reference sets or estimate neighbourhoods from vectors. The rank histograms cannot recover individual predictions or pair the same targets across methods. Figure 3a–e uses the deposited panel data for the projection and neighbourhood displays. The analysis can be run with the entire `data/` folder absent. That folder is used by the independent checks and figure redraws.
