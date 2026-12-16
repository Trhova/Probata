# Recomputing the ranks from sequence

`scripts/analyse.py` runs from the repository alone, because `inputs/target_ranks.csv.gz`
holds the per-target held-out ranks the paper reports. This document describes the stage
before that: producing those ranks from the benchmark's sequences, so the search itself is
reproducible and not only its outcome.

## What the benchmark release provides

[Probata v1.0.0](https://doi.org/10.5281/zenodo.25186455) holds the sequences and the search
definitions:

| File | Contents |
|---|---|
| `probata.fasta` | the 544 catalogue entries |
| `background.fasta.gz` | the 96,244 shared background proteins |
| `fold_assignments.tsv` | the dependency group and held-out fold of each entry |
| `searches.json` | the 33 searches, as targets and eligible references |

The repository carries the same cohort and search definitions in `inputs/cohort.csv` and
`inputs/searches.json`, keyed by sequence hash, together with the identity table the
restricted conditions use and the bank table the fitted readouts use.

Everything else is produced locally: the embeddings with `scripts/extract_embeddings.py`,
the BLAST alignments with BLAST+, and the PLMSearch scores with the released model.

## Embeddings

```sh
python scripts/extract_embeddings.py --encoder ESM-C_6B \
    --targets probata.fasta --background background.fasta.gz \
    --cache ~/.cache/huggingface --out vectors/
```

Run this once per encoder, with the same sequence files, into the same directory. Each run
writes `<encoder>.npy` and an extraction receipt, and writes or confirms `ids.tsv`, the row
axis all four arrays share. `probata/embeddings.py` documents the layout and gives the
digest of the published axis, which `scripts/search.py` prints for the store it reads.

Extraction is the only stage that needs a GPU. The encoders are pinned by revision or weight
digest in the script, which also records the native residue limit, the dtype and the
tokenisation each one needs. Sequences longer than an encoder's native context are
unsupported rather than truncated; excluding every protein unsupported by any encoder is
what reduces the 100,000-protein core background to the 96,244 proteins of the release.

The fitted readouts additionally need the external bank: 4,000 unlabelled proteins, 2,000
for fitting and 2,000 for selecting the regularisation. `inputs/bank.tsv.gz` gives their
sequence hashes, groups and splits, and `--bank` adds their sequences to the store. **The
bank sequences are not part of the v1.0.0 release.** Without them, `--stage direct` and
`--stage sequence` run and `--stage fitted` does not.

## BLAST

The published alignments come from BLAST+ 2.16.0, with one database and one search per
held-out search:

```sh
makeblastdb -in candidates.fasta -dbtype prot -parse_seqids -out blastdb
blastp -query references.fasta -db blastdb \
    -evalue 1000 -max_target_seqs "$(grep -c '^>' candidates.fasta)" -max_hsps 1 \
    -num_threads 4 -outfmt "6 qseqid sseqid evalue bitscore" -out native.tsv
```

`references.fasta` holds the search's eligible references. `candidates.fasta` holds the
candidate set it searches: the shared background plus that search's held-out targets, which
is the candidate axis `probata/evaluation.py` ranks against. `-max_target_seqs` was set to
the number of sequences in the database, so no reported alignment is dropped; it ranged from
100,005 to 100,101 over the 33 published searches. `-max_hsps 1` keeps the best alignment
per pair, which is the one the pooling rules use. Every other parameter was left at its
BLAST+ default, including the scoring matrix, the gap costs, the word size,
composition-based statistics and query filtering. `-num_threads` does not affect the result.

`probata/sequence_baselines.py` reads one `<endpoint>_fold<n>/alignments.tsv.gz` per search,
with the columns `reference`, `candidate`, `evalue`, `bitscore`: the four `blastp` columns
above, with the query and subject names resolved to sequence hashes.

Two differences between the published runs and a run built from the release are worth
knowing. The published databases were the 100,000-protein core background plus that fold's
held-out entries, about 3% larger than a database built from the release's 96,244-protein
background; bit scores do not depend on database size, but E-values do, by roughly a
hundredth of a log unit. The E-value control also replaces an exact zero with the smallest
nonzero E-value anywhere in the benchmark, which was 1.28 × 10⁻¹⁸⁰ in the published runs.
`scripts/search.py` reads that value from `evalue_floor.json` beside the alignments, and
recomputes it from the alignments themselves when the file is absent.

## PLMSearch

The scores come from the released model, at
[`maovshao/PLMSearch`](https://github.com/maovshao/PLMSearch) commit
`d6df1dc11fbdabb1365f183ac05f509e2d758636`, with the authors' `plmsearch_data` bundle
(`plmsearch_data.tar.gz`, SHA-256 `c88d7fff5dc69fecfed8c58060e00845f98ee869f4c1aa3844253749de0a19ea`,
from the project's download page or [Zenodo](https://zenodo.org/records/11480660)). The
bundle supplies:

| Asset | SHA-256 |
|---|---|
| `model/plmsearch.sav`, the similarity predictor | `a65ec7676a9e33bf4ecb6256ad42d2ee17e7ddc1ab93d799a93ad4b21b6aea3a` |
| `model/esm/esm1b_t33_650M_UR50S.pt`, its encoder | `0569754efaff7dcb7e068c27367bc73f10afb4b450ea30aac30d9bc60783a8b1` |
| `Pfam_db/Pfam-A.hmm` | `31b539c4dc08ac86daa73bd602878433bda378bd9f199e521a805cd5dde1d763` |
| `Pfam_db/Pfam-A.clans.tsv` | `6c869a92549473aac016f3c44a7b06d5b2a18673163325a09fefa0776749c982` |

The run has three parts.

**Embeddings.** ESM-1b 650M at the digest above, the mean over residues of the final layer in
float32, at most 1,022 residues, width 1,280. This is the model's own representation, not the
`ESM-1b_650M` array of the vector store, which pools in float64.

**Pfam annotation.** PfamScan over every protein, with HMMER 3.4, parsed with PLMSearch's
own `plmsearch/pfam_generate.py`:

```sh
perl plmsearch_data/PfamScan/pfam_scan.pl \
    -fasta shard.fasta -dir plmsearch_data/Pfam_db -outfile shard.pfam -cpu 1
```

No threshold options were passed, so PfamScan's defaults apply: the Pfam gathering
thresholds. `-cpu` does not affect the result.

**Scoring and the clan gate.** `plmsearch_search` scores a reference-candidate pair as the
cosine of their embeddings when that cosine exceeds 0.995, and as the cosine multiplied by
the similarity predictor's output otherwise. Each reference then returns the candidates
sharing one of its Pfam clans, where a family without a clan stands for itself; when no
candidate shares a clan, or exactly one does and its score is at least 0.999, the reference
returns every candidate instead. A candidate's score is the highest score any eligible
reference returned for it, and a candidate no reference returned is unranked.

`probata/sequence_baselines.py` reads `scores.npy`, `references.tsv.gz` and `clans.tsv.gz`
and applies that gate; its docstring gives the three files' shapes and columns.

The Pfam release behind `plmsearch_data/Pfam_db` is identified by the digests above and not
by a release number, which the published runs did not record.

## Running the stages

```sh
python scripts/search.py --vectors vectors --stage direct
python scripts/search.py --vectors vectors --stage fitted
python scripts/search.py --vectors vectors --stage sequence \
    --alignments alignments --plmsearch plmsearch
python scripts/search.py --merge
python scripts/compare_ranks.py
python scripts/analyse.py --ranks recomputed/target_ranks.csv.gz --out recomputed/results
```

Each stage writes one file per encoder under `--out`, which defaults to `recomputed/`.
`--merge` concatenates those files into `recomputed/target_ranks.csv.gz`, so stages can be
run in any order and over several sessions, and `scripts/compare_ranks.py` reports the
agreement between that table and the archived ranks in `inputs/`, per procedure. All of it
runs on CPU; `python scripts/search.py --help` gives the wall times and memory each stage
needs. [The reproduction report](../reports/reproduction.md) records the agreement reached
from the published vectors and alignments, and the cause of every difference.
