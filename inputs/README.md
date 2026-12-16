# Benchmark definition and archived ranks

These files define the benchmark and hold the per-target outcome of every published search. They are the inputs of the statistics layer and of the recomputation: `scripts/search.py` reads the cohort and the search definitions to produce ranks from embeddings and alignments, and `scripts/compare_ranks.py` matches those ranks against the archived ones here. All computations run on CPU.

## Files

| File | Unit | Contents |
|---|---|---|
| `cohort.csv` | 544 catalogue entries | Endpoint, collection, product identifier, dependency group, zero-based fold, sequence SHA-256 and length. |
| `searches.json` | 33 held-out searches | Search identifier, endpoint, held-out fold, and the product identifiers of its targets and its eligible references. |
| `searches.csv` | 33 held-out folds | Endpoint, collection, fold, and the numbers of targets, dependency groups and background entries. |
| `reference_identity.csv.gz` | 83,654 retained target–reference pairs | Global sequence identity below a ceiling of 30%, 40% or 50%. Pairs above every ceiling are absent. |
| `target_ranks.csv.gz` | 87,584 ranks | One row per target, procedure, reference condition and search: `method, rule, condition, endpoint, fold, target, rank`. Rank 1 is the best match and 0 an unranked target. |
| `draws.csv.gz` | 100,800 paired draws | Hits in the first 25 positions per endpoint, summed over that endpoint's folds, for 100 draws at each of eight reference counts and 18 procedures. |
| `bank.tsv.gz` | 4,000 bank proteins | Sequence SHA-256, dependency group and split (`train` or `dev`) for the external proteins the fitted readouts use as unlabelled zeros. |
| `SHA256SUMS` | One digest per file | Checked at the start of `scripts/analyse.py`. |

`target_ranks.csv.gz` holds 161 combinations of procedure and reference condition, each accounting for all 544 targets. The 133 combinations the paper displays reproduce every one of the 68,419 rank bins of the published histograms exactly. The remaining 28 are additional pooling depths and the group-pooled rule, which the figures do not show. Collapsing the table to bins is `rank_histogram` in `scripts/analyse.py`; the statistics never read a target identifier.

Sequences, fold assignments and search definitions also appear in the benchmark release, [Probata v1.0.0](https://doi.org/10.5281/zenodo.25186455); the product identifiers used here are that release's. The embeddings, alignments and PLMSearch scores that `scripts/search.py` consumes are not stored here: [recomputing the ranks from sequence](../docs/recomputing_ranks.md) describes how to produce them.

## Metrics

Each fold has N candidates, comprising the background and the fold's held-out targets. The ordinary endpoint recall at depth k is the number of targets with ranks 1 through k divided by the number of targets. For normalized recovery at 25 the denominator is the sum of min(25, fold size) across that endpoint's folds. For fluorescence it is 89. In the restricted-reference experiment each target has its own search, so normalized recovery is left blank.

The full-ranking area is the mean contribution over all targets, expressed as a percentage. A target ranked r contributes log(N/r) / log(N). An unranked target contributes zero. Each contribution uses its own fold size. The curves are cumulative step functions saved at observed ranks. At a depth before the first hit the value is zero. At other depths take the value at the last rank at or below that depth.

The weights in `results/weights.csv` apply to endpoint percentages. The four antibiotic endpoints share one quarter of the four-collection mean. The seven-endpoint mean gives all endpoints equal weight. The pooled result gives all targets equal weight. Counts in `scores.csv` are sums, so dividing counts cannot reproduce a collection-weighted percentage.

## Procedure labels

- `top1` through `top10` denote the number of reference scores combined; the paper displays one to eight. `white` denotes whitening. `logistic` and `white_logistic` identify the fitted classifiers. `evalue7` is the BLAST E-value control.
- `raw/top1`, `raw/top4` and their `w1.0_s0/` counterparts preserve the separate supplementary rank archive's precision and tie conventions. The panel checker selects the appropriate version for each comparison.
- `none`, `random30` and `id30` denote the original references, size-matched random reference sets and restricted reference sets, respectively. `id40` and `id50` are the same identity rule at the other two ceilings, present for ProstT5 and PLMSearch at depth one. 524 of the 544 targets have at least one reference below 30% identity; all 544 have one below 40% and 50%.
- In the sensitivity table, the source codes A and B denote the original one- and four-match procedures, C and D their whitened counterparts. A′ and B′ identify the corresponding BLAST comparisons. Differences are computed on the same draw before averaging or taking the 2.5th and 97.5th percentiles. The all-reference row is calculated from the ranks once.

## Precision of the archived ranks

The archived ranks come from the runs that produced the paper, which were not computed at one precision. The three original encoders' ranks come from float64 similarities; the ProstT5 ranks come from float32 similarity matrices. `scripts/search.py` computes every raw-space similarity in float64, so a target whose score sits within float32 resolution of its neighbour can move by one place against the ProstT5 archive. [The reproduction report](../reports/reproduction.md) gives the measured size of this effect and of every other difference.

## Scope

These files start after scoring for the statistics layer and before scoring for the recomputation. They do not contain embeddings, alignment scores, model weights or the sequences themselves. Figure 3a–e is drawn from the panel tables in `data/` for the projection and neighbourhood displays. `scripts/analyse.py` can be run with the entire `data/` folder absent; that folder is used by the independent checks and the figure redraws.
