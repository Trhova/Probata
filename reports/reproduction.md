# Reproducing the published ranks

`scripts/search.py` recomputes the held-out ranks from per-protein embeddings and the output of BLAST and PLMSearch. `scripts/compare_ranks.py` matches every recomputed rank against the archived rank of the same target, procedure and search in `inputs/target_ranks.csv.gz` and reports agreement per rule.

This report records the result of that comparison, including every discrepancy and its cause. Figures are counts of individual target ranks, not of searches or procedures.

## Result

75,535 of 75,616 archived target ranks reproduce exactly: 99.8929%.

| Encoder or baseline | Stage | Ranks | Exact | Largest shift | Exact |
|---|---|---:|---:|---:|---:|
| ESM-1b 650M | raw retrieval | 7,616 | 7,616 | 0 | 100% |
| ESM-1b 650M | whitened retrieval | 7,616 | 7,616 | 0 | 100% |
| ESM-1b 650M | fitted readouts | 1,088 | 1,088 | 0 | 100% |
| ProtT5 XL | raw retrieval | 7,616 | 7,616 | 0 | 100% |
| ProtT5 XL | whitened retrieval | 7,616 | 7,616 | 0 | 100% |
| ProtT5 XL | fitted readouts | 1,088 | 1,088 | 0 | 100% |
| ESM-C 6B | raw retrieval | 7,616 | 7,616 | 0 | 100% |
| ESM-C 6B | whitened retrieval | 7,616 | 7,600 | 1 | 99.79% |
| ESM-C 6B | fitted readouts | 1,088 | 1,078 | 1 | 99.08% |
| ProstT5 | raw retrieval | 7,616 | 7,590 | 2 | 99.66% |
| ProstT5 | whitened retrieval | 7,616 | 7,614 | 1 | 99.97% |
| ProstT5 | fitted readouts | 1,088 | 1,070 | 96 | 98.35% |
| BLAST | bit-score depths 1 to 10 | 7,616 | 7,607 | 41 | 99.88% |
| PLMSearch | clan-gated best match | 2,720 | 2,720 | 0 | 100% |

Retrieval covers pooling depths one to ten in both spaces plus depths one and four under the `id30` and `random30` conditions; PLMSearch covers all five reference conditions.

Of the 81 differing ranks, 6 cross depth 25 and 11 cross depth 100, and all 17 belong to one search of one procedure (below). The other 64 are shifts of one or two places far from any reported depth.

## Where the recomputation differs

**ProstT5 retrieval, 28 of 15,232 ranks, shifts of one or two.** The published ProstT5 ranks were computed from float32 similarity matrices; `scripts/search.py` computes every raw-space similarity in float64. For 9 of the 10 unrestricted raw-space differences, recomputing the same search in float32 reproduces the archived rank exactly. The tenth, `PLA` fold 0 `CAI96942.1` at depth two, is an exact float32 tie: in float32 the target and the next candidate receive the bit-identical score 0.9883830547332764 and the sequence-hash tie-break puts the target first at rank 19, while in float64 the two scores differ by 5 × 10⁻⁷ and the target falls to rank 20.

**ESM-C whitened retrieval, 16 of 7,616 ranks, shifts of one.** The whitening projection is formed from an eigendecomposition of the background covariance. The eigenvectors are reproducible only to the rounding of `eigh` and of the float64 block accumulation: the recomputed projection matches the archived one to 1.5 × 10⁻⁵ for ESM-C, 4.8 × 10⁻⁷ for ProtT5 and 2.4 × 10⁻⁷ for ESM-1b, and the background mean is bit-identical for all four encoders. Cosine similarity is invariant to the orthogonal part of the projection, so only candidates separated by less than that rounding can swap. The ProstT5 projection differs from the archived one by 258 in the worst coordinate, because the published ProstT5 transform was fitted on the background in a permuted row order and the badly conditioned directions carry column scales up to 1.9 × 10⁵; the whitened cosines nevertheless agree to 1.2 × 10⁻⁷ and the whitened ProstT5 ranks reproduce 7,614 of 7,616.

**Fitted readouts, 10 of 4,352 ranks outside ProstT5, shifts of one.** The recomputation scores candidates with one matrix product using the weight `coef_ / scale_` and a matching offset instead of standardising every candidate block, which reproduces the model's decision function to about 4 × 10⁻¹⁵. Candidates separated by less than that can swap.

**ProstT5 fitted readout, tetracyclines fold 2, 18 of 20 targets, shifts of 7 to 96.** The inner selection ranks held-out references against the bank's validation split and prefers the stronger regularisation on an exact tie. For this one search all four grid values give an identical objective, −1.1183857638489134, because every validation reference ranks first under every one of them. The tie rule picks C = 0.001; the published ranks correspond to C = 0.01, which reproduces all 20 targets exactly. A census over all 33 ProstT5 searches finds this is the only four-way tie, and the other 32 searches reproduce the archive exactly. These 18 ranks are the only recomputed ranks that move a published hit count.

**BLAST depth seven, bacteriocin, 9 of 544 ranks, shifts of 1 to 41.** Bit-score depths one to six and eight to ten were replayed from the frozen alignment scores for the published edition and reproduce exactly at every depth. Depth seven was already present for the 28 unchanged folds and was carried forward from an earlier computation, which the aggregation keeps with its own tie rule and precision; the completion table that filled the other depths contains no depth-seven row for bacteriocin for that reason. The difference is therefore between two archives, with the recomputation agreeing with the newer one at every neighbouring depth.

## How large these differences are relative to the archive

The archive holds some procedures twice: `raw/top1`, `raw/top4`, `w1.0_s0/top1` and `w1.0_s0/top4` are the same quantities as `top1`, `top4`, `white1` and `white4`, carried from a supplementary rank archive with its own precision and tie conventions. Those duplicates do not agree with each other either:

| Encoder | `raw/top1` vs `top1` | `raw/top4` vs `top4` | `w1.0_s0/top1` vs `white1` | `w1.0_s0/top4` vs `white4` |
|---|---:|---:|---:|---:|
| ESM-1b 650M | 518 / 544 | 527 / 544 | 544 / 544 | 544 / 544 |
| ProtT5 XL | 544 / 544 | 544 / 544 | 544 / 544 | 544 / 544 |
| ESM-C 6B | 537 / 544 | 542 / 544 | 544 / 544 | 543 / 544 |

The recomputation differs from the archive by less than the archive differs from itself on the same quantity.

## Effect on the published statistics

`scripts/analyse.py --ranks recomputed/target_ranks.csv.gz` runs the published statistics on the recomputed ranks. Of the 1,529 score cells present in both runs, 1,518 belong to procedures other than the ProstT5 fitted readout, and for those:

| Statistic | Cells that differ | Largest difference |
|---|---:|---:|
| recall@25 | 0 | 0 |
| recall@100 | 0 | 0 |
| normalized recovery@25 | 0 | 0 |
| hits@25, hits@100 | 0 | 0 |
| full log-rank area | 123 | 0.051 pp |

The median nonzero area difference is 1.5 × 10⁻⁶ percentage points; the largest, 0.051 pp, is the ESM-C fitted readout on trimethoprim, where two of the ten single-rank shifts fall among the first twelve places of a 64-target endpoint.

The ProstT5 fitted readout is the one procedure whose published numbers move, through the regularisation tie in tetracyclines fold 2:

| Scope | recall@25 published | recall@25 recomputed | normalized@25 published | normalized@25 recomputed |
|---|---:|---:|---:|---:|
| tetracyclines | 81.25 | 68.75 | 81.25 | 68.75 |
| resistance | 62.60 | 59.47 | 62.60 | 59.47 |
| four-collection mean | 48.68 | 47.90 | 56.53 | 55.75 |
| seven-endpoint mean | 54.65 | 52.86 | 59.13 | 57.35 |
| all 544 targets | 54.23 | 53.13 | — | — |

The six other ProstT5 fitted cells, and every cell of every other procedure, are unchanged.

## Checks outside the rank table

The E-value control's per-target ranks are not part of the archived rank table; the published result is one hit count per endpoint. The recomputation reproduces all seven exactly: D-cycloserine 14, PLA 18, bacteriocin 50, beta-lactams 57, fluorescence 64, tetracyclines 47, trimethoprim 62, with the benchmark-wide smallest nonzero E-value recovered as 1.28 × 10⁻¹⁸⁰ from the alignment archive.

Collapsing `inputs/target_ranks.csv.gz` to rank bins reproduces all 68,419 bins of the published histograms exactly, and `scripts/verify_analysis.py` matches 13,040 values in 34 panel tables from those ranks.

## Not recomputed

Twenty-two archived procedures, 11,968 ranks, have no recomputed counterpart:

- `raw/top1`, `raw/top4`, `w1.0_s0/top1` and `w1.0_s0/top4` for the three original encoders are the same procedures as `top1`, `top4`, `white1` and `white4` under a second label; one computation cannot produce both labels' precision conventions at once.
- `raw/grp4` and `w1.0_s0/grp4` for the three original encoders pool reference scores by dependency group rather than by depth, a supplementary rule the figures do not display.
- `SAE top1` and `SAE logistic` score a sparse autoencoder feature space that is not part of the four-encoder comparison.
- `ProstT5 top1` under `id40` and `id50`: the recomputation covers those two conditions for BLAST and PLMSearch but, for the encoders, only the three conditions the paper's figures use.

The reference-count sweep behind Figure S1c and Table S4b is also not recomputed: it rescores 26,400 reference subsets per procedure. `inputs/draws.csv.gz` holds its per-draw hit counts and `scripts/analyse.py` aggregates them, reproducing all 810 combinations of procedure, sample size and reporting scope.

## Provenance of the comparison

The recomputation read the vectors the published runs used, extracted from the authors'
frozen stores rather than re-extracted on a GPU, and the raw output of the two sequence
search tools. SHA-256 of each input, as read:

| Input | Bytes | SHA-256 |
|---|---:|---|
| `ids.tsv` | 7,633,733 | `94ba15b91fbc5cb37cef169f0feb189ab66497745c37a37ff30566dfc0b1b920` |
| `bank.tsv` | 540,031 | `678769abf2d8201ea6969ec5a28a411a9212a841c8ca91b16370e1810e5a222d` |
| `ESM-1b_650M.npy` | 516,034,688 | `1748620f8cc5b2e7139a670fabe30b2c5eff0a8dec375e54543575fbd6b5494c` |
| `ProtT5_XL_encoder.npy` | 412,827,776 | `ceaa677c03928183a3deccc6cd90d26293556a451fc902d4a303451e12e3c58f` |
| `ESM-C_6B.npy` | 1,032,069,248 | `66141ee440f77691e3907b25a7b386ea575c54c74ee7b32767e2d113a28b1bf9` |
| `ProstT5.npy` | 412,827,776 | `b479932298535f7d1b979790b2d631cfb9fe29bf13b9eb044d5f581a85359b4d` |
| `plmsearch/scores.npy` | 421,221,504 | `9903f7559c388e8d37a0f835d8445501bf74c5e659a5a859282fea8aa2728f23` |
| `plmsearch/references.tsv.gz` | 20,702 | `03bb76cff020331d07591c24c15eb83170715de23cb72adcb98923ce3edb3ddf` |
| `plmsearch/clans.tsv.gz` | 3,937,596 | `a85486e50dfbb97f44f980f9806a8d8bf67256853b09a8c6572e419a3b688f31` |
| `alignments/evalue_floor.json` | 185 | `05b4f7fb049c897c1176e55e3d9350889c95ca66d04c36004914f18af537d2c4` |

The row axis of the four arrays hashes to
`62c2d52e882f210fa2db09ef59fe64bd208322426a2518d5387889dc40bf71d2`, which
`probata.embeddings.VectorStore.axis_sha256` recomputes and `scripts/search.py` prints. The
`bank.tsv` above is `inputs/bank.tsv.gz` uncompressed, byte for byte. The alignments were
33 per-search tables totalling 56,381,099 bytes, read from the archived BLAST runs described
in [recomputing the ranks from sequence](../docs/recomputing_ranks.md).

The stage files in `recomputed/` are the output of that comparison, and
`recomputed/target_ranks.csv.gz` is their merge. Re-running a stage on the same inputs
reproduces its file byte for byte.
