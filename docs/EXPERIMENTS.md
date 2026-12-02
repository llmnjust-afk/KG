# Experiments — what was actually run

Everything below was executed on the delivery machine: 4 GB RAM, **CPU only**,
no GPU, no network, no paid API. Timings are wall clock from that machine and will
vary by roughly ±50 % elsewhere.

**Read this first:** every number in this file comes from a *synthetic* corpus with a
known latent process. Nothing here is evidence about real opinion dynamics.

---

## 1. Environment

```bash
python3 --version        # 3.11.2
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python3 -m pytest tests -q
```

Verified result:

```
33 passed in 5.4s
```

Test inventory:

| File | Covers |
|---|---|
| `test_metrics.py` | macro-F1 / R@k / MRR / nDCG / MAE against hand-computed values; NaN policy |
| `test_changepoint.py` | planted step detected, flat series rejected, `min_delta` and penalty behaviour, global bin grid |
| `test_schema.py` | three-timestamp invariants, dangling references, `none`-with-time |
| `test_temporal_leakage.py` | candidate bounds, future-edge traversal, late-arriving observation, leaky flag, gold-isolation |
| `test_graph_builder.py` | node types, object edges, edge availability = max(endpoints), cutoff-respecting subgraph |
| `test_end_to_end.py` | all five methods run, determinism, ablation moves a ranking, corpus round-trip |

The two that matter most for the claim are
`test_temporal_leakage.py::test_methods_do_not_read_gold` (replacing every gold label
with noise leaves TERGRA's ranking bit-identical) and
`test_temporal_leakage.py::test_late_arriving_observation_is_invisible`.

---

## 2. Corpus

```bash
kgor generate --config configs/default.yaml --out data/synthetic
```

```
entities        1,491
events          1,086
observations   74,109
queries            48
gold               48
labels: none 20 · neg_to_pos 12 · pos_to_neg 16
reference evidence events: 32
detector↔planted gold agreement: 0.812
generate 9 s · build-graph 21 s
```

```bash
kgor build-graph --config configs/default.yaml
kgor audit        --config configs/default.yaml > results/audit.json
```

`results/audit.json` (committed):

| Check | Result |
|---|---|
| graph size | 76,686 nodes · 195,481 undirected edges · 1,086 events |
| candidate scope | 17,600 candidates checked, **0 violations** |
| bounded traversal | 308,782 edge visits, **0 violations**, recomputed independently |
| nodes only reachable if the cutoff is disabled | **27,168** |
| reference evidence visible at `analysis_time` | 32 / 32 (**100 %**) |
| temporal order train→test | ok |

The 27,168 nodes are the point: the availability gate is load-bearing, not
decorative. The 100 % evidence visibility is a fairness check — if most reference
evidence were invisible, no method could succeed and the failure would be in the task
design, not the methods.

---

## 3. Main comparison (scene = all, 48 queries, 28 with evidence)

*Superseded by §5 (200 queries x 5 seeds); kept because it is the single-run baseline
that `scripts/reproduce.sh` regenerates.*

```bash
kgor run --config configs/default.yaml --methods all --scene all --run-name main
```

~35 s. Source: `results/main/summary.md`.

| method | macro-F1 | acc | loc-MAE (d) | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| **tergra** | **0.837** | **0.833** | 2.31 | **1.000** | **1.000** | **0.923** | **0.945** |
| tergra_no_shift | 0.837 | 0.833 | 2.31 | 1.000 | 1.000 | 0.923 | 0.945 |
| tergra_no_lexical | 0.837 | 0.833 | 2.31 | 0.911 | 1.000 | 0.876 | 0.909 |
| tergra_no_temporal | 0.837 | 0.833 | 2.31 | 1.000 | 1.000 | 0.851 | 0.892 |
| tergra_no_changepoint | 0.837 | 0.833 | 2.31 | 0.982 | 0.982 | 0.661 | 0.741 |
| tergra_no_change_prior | 0.837 | 0.833 | 2.31 | 1.000 | 1.000 | 0.693 | 0.771 |
| tergra_no_graph | 0.837 | 0.833 | 2.31 | 0.696 | 0.804 | 0.475 | 0.542 |
| graph_community | 0.281 | 0.417 | 12.94 | 0.714 | 1.000 | 0.340 | 0.507 |
| lsa_dense | 0.521 | 0.563 | 1.87 | 0.429 | 0.732 | 0.285 | 0.391 |
| changepoint_only | 0.837 | 0.833 | 2.31 | 0.268 | 0.429 | 0.161 | 0.212 |
| bm25 | 0.661 | 0.688 | 1.34 | 0.179 | 0.786 | 0.161 | 0.303 |
| recent | 0.198 | 0.396 | 20.03 | 0.000 | 0.000 | 0.000 | 0.000 |

### What can be concluded

* **Graph proximity conditioned on the changepoint is the dominant mechanism.**
  Removing the graph costs 0.448 MRR; removing the changepoint costs 0.262 MRR.
  The static-graph control (`graph_community`, MRR 0.340) shows that having a graph
  is not sufficient — it must be used in a time-conditioned way.
* **Flat retrieval fails on this task** even when its reversal head is decent:
  `bm25` gets macro-F1 0.661 but MRR 0.161, i.e. it offers a defensible verdict and
  an unhelpful reading list.
* **`shift` contributes nothing.** `tergra_no_shift` is identical to full on every
  metric. Do not present it as a contribution.
* **`temporal` looks modestly helpful here** (−0.072 MRR when removed), and **that
  reading is wrong**: §5 shows the term is redundant with `shift`, not necessary. The
  leave-one-out number below (and this one) cannot distinguish "helpful" from
  "replaceable"; `tergra_no_change_prior` is the ablation that can, and even at this
  48-query scale it drops MRR to 0.693 with R@1 at 0.411 while R@5 stays 1.000.

### What cannot be concluded

* `loc-MAE` is defined only on queries a method localises. `tergra` localises 26 of
  28 positives, `bm25` only 13. `bm25`'s lower MAE (1.34 d vs 2.31 d) is measured on
  the easy half of the task and is **not** a win.
* Differences of one query are 0.036 MRR at this size. The `tergra` vs
  `tergra_no_temporal` gap (0.923 vs 0.851) is ~2 queries; treat it as suggestive.
* The reversal head is shared by all TERGRA variants, so its macro-F1 is identical
  across them by construction. Only the retrieval baselines differ on that head.

---

## 4. Held-out scene

*Single-run 9-query scene; superseded by §5.5.*

### 4.1 Test scene with the a-priori default weights

```bash
kgor run --config configs/default.yaml --methods all --scene test --run-name test_scene
```

9 queries, 7 with evidence. Source: `results/test_scene/summary.md`.

| method | macro-F1 | loc-MAE (d) | R@5 | MRR |
|---|---|---|---|---|
| tergra | 0.722 | 5.32 | 1.000 | **0.857** |
| tergra_no_graph | 0.722 | 5.32 | 0.714 | 0.398 |
| tergra_no_lexical | 0.722 | 5.32 | 0.857 | 0.804 |
| tergra_no_temporal | 0.722 | 5.32 | 1.000 | 0.786 |
| tergra_no_changepoint | 0.722 | 5.32 | 1.000 | 0.786 |
| tergra_no_change_prior | 0.722 | 5.32 | 1.000 | 0.571 |
| graph_community | 0.333 | 11.27 | 0.643 | 0.313 |
| lsa_dense | 0.262 | 5.10 | 0.357 | 0.238 |
| bm25 | 0.667 | 0.57 | 0.143 | 0.157 |
| recent | 0.067 | n/a | 0.000 | 0.000 |

Localisation degrades on this scene (MAE 5.32 d, median 1.11 d): one gross
mislocalisation dominates the mean. That is reported as-is; the median is the honest
summary statistic at this sample size.

### 4.2 Validation-only weight search

```bash
kgor tune --config configs/default.yaml --run-name main     # 112 configs, ~78 s
```

Search space: `temporal ∈ {0, .5, 1}`, `tau_days ∈ {5, 15, 30}`,
`graph ∈ {0, .5, .8, 1}`, `shift ∈ {0, .6}`, `lexical ∈ {0, .3}`.
Selection key: MRR, then R@5, then −MAE, on the **10 validation queries only**.

Selected: `temporal=0.0, graph=0.5, shift=0.0, lexical=0.3` (val MRR 1.000, R@5 1.000).
Full grid in `results/main/grid.json`; selected config in `results/main/best.yaml`.

### 4.3 The tuned configuration transfers *worse*

```bash
kgor run --config results/main/best.yaml --methods tergra --scene test --run-name tuned_test
```

| configuration | test MRR | test R@5 |
|---|---|---|
| a-priori defaults (`configs/default.yaml`) | **0.857** | 1.000 |
| validation-selected (`results/main/best.yaml`) | 0.500 | 1.000 |

This is the most useful negative result in the round. With 10 validation queries the
grid search picks a configuration that does not transfer; the configuration fixed
*a priori* is better on the held-out scene. The conclusion is not "tuning is bad" but
"this corpus is too small to tune on" — the full experiment must have ≥ 200 queries
before any weight search is defensible.

It also means the val-selected `temporal=0` must **not** be read as evidence that the
temporal component is useless. The correct statement is that the current corpus cannot
resolve the question.

---

## 5. Multi-seed evaluation (200 queries x 5 seeds) — primary evidence

Everything above comes from one 48-query corpus. This section is the version the paper
should quote: `configs/scale.yaml` (200 topics, 12 authors each, 180 days,
123,805 observations, 4,541 events, 130,950 graph nodes, 338,435 edges), run with five
seeds that change the latent process, the corpus, the graph *and* the 120/40/40
train/val/test split.

```bash
bash scripts/multiseed.sh              # ~4.5 min per seed, CPU only
python3 scripts/aggregate_multiseed.py # mean ± SD across seeds, paired CIs
```

Outputs: `results/multiseed/aggregate.{json,md}`, `results/multiseed/seed_*/`,
`results/multiseed/audits/seed_*.json`. Each seed writes its own corpus
(`data/multiseed/seed_*`) and graph cache (`cache/multiseed/seed_*`), so no seed can
reuse another seed's artefacts.

### 5.1 Leakage audit, re-run independently for every seed

| seed | candidate-scope violations | future-edge violations | nodes hidden by the cutoff | gold visible | split order |
|---|---|---|---|---|---|
| 13 | 0 / 200 queries | 0 / 533,051 edge visits | 46,507 | 1.000 | ok |
| 29 | 0 | 0 | 47,021 | 1.000 | ok |
| 47 | 0 | 0 | 45,918 | 1.000 | ok |
| 71 | 0 | 0 | 45,590 | 1.000 | ok |
| 97 | 0 | 0 | 45,650 | 1.000 | ok |

The cutoff binds on ~35 % of the graph in every seed (46k of 131k nodes are reachable
only if `available_at` is ignored), so the zero violations are not vacuous.

### 5.2 All queries (200 per seed), mean ± SD over seeds

| method | macro-F1 | loc-med (d) | loc-MAE (d) | R@1 | R@5 | R@10 | MRR | nDCG@10 | localised |
|---|---|---|---|---|---|---|---|---|---|
| **tergra** | **0.79 ± 0.03** | 1.00 ± 0.11 | 2.37 ± 0.57 | **0.73 ± 0.07** | 0.94 ± 0.02 | 0.95 ± 0.02 | **0.88 ± 0.04** | **0.88 ± 0.04** | 134/136 |
| tergra_no_change_prior | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.40 ± 0.04 | 0.98 ± 0.01 | 1.00 ± 0.00 | 0.69 ± 0.03 | 0.77 ± 0.02 | 134/136 |
| tergra_no_graph | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.21 ± 0.03 | 0.41 ± 0.04 | 0.53 ± 0.04 | 0.33 ± 0.03 | 0.36 ± 0.03 | 134/136 |
| tergra_no_changepoint | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.39 ± 0.05 | 0.95 ± 0.02 | 0.96 ± 0.02 | 0.68 ± 0.03 | 0.74 ± 0.02 | 134/136 |
| tergra_no_temporal | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.71 ± 0.05 | 0.99 ± 0.00 | 1.00 ± 0.00 | 0.88 ± 0.02 | 0.91 ± 0.02 | 134/136 |
| tergra_no_lexical | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.72 ± 0.06 | 0.87 ± 0.03 | 0.89 ± 0.04 | 0.84 ± 0.04 | 0.84 ± 0.04 | 134/136 |
| tergra_no_shift | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.73 ± 0.05 | 0.94 ± 0.03 | 0.97 ± 0.02 | 0.87 ± 0.03 | 0.88 ± 0.03 | 134/136 |
| graph_community | 0.34 ± 0.03 | 4.43 ± 3.07 | 8.09 ± 1.59 | 0.05 ± 0.01 | 0.85 ± 0.03 | 1.00 ± 0.00 | 0.34 ± 0.01 | 0.51 ± 0.00 | 46/136 |
| lsa_dense | 0.52 ± 0.03 | 1.20 ± 0.31 | 3.04 ± 0.41 | 0.11 ± 0.02 | 0.51 ± 0.03 | 0.64 ± 0.04 | 0.29 ± 0.02 | 0.37 ± 0.02 | 60/136 |
| bm25 | 0.57 ± 0.04 | 1.22 ± 0.23 | 2.66 ± 0.42 | 0.09 ± 0.02 | 0.59 ± 0.03 | 0.95 ± 0.01 | 0.31 ± 0.02 | 0.46 ± 0.01 | 68/136 |
| changepoint_only | 0.79 ± 0.03 | 1.00 ± 0.11 | 2.37 ± 0.57 | 0.01 ± 0.01 | 0.04 ± 0.02 | 0.09 ± 0.02 | 0.03 ± 0.01 | 0.04 ± 0.01 | 134/136 |
| recent | 0.15 ± 0.02 | 24.67 ± 0.00 | 24.67 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/136 |

`localised` is the number of the 136 evidence-bearing queries on which the method emits
a reversal and therefore a timestamp; it is the denominator of every `loc-*` cell.

### 5.3 Paired comparison against `tergra` (same seed, same corpus)

| method | ΔMRR | 95% CI | seeds where `tergra` wins |
|---|---|---|---|
| recent | +0.876 | [+0.827, +0.924] | 5/5 |
| changepoint_only | +0.848 | [+0.800, +0.897] | 5/5 |
| lsa_dense | +0.581 | [+0.527, +0.636] | 5/5 |
| bm25 | +0.569 | [+0.500, +0.639] | 5/5 |
| tergra_no_graph | +0.543 | [+0.476, +0.611] | 5/5 |
| graph_community | +0.533 | [+0.493, +0.573] | 5/5 |
| tergra_no_changepoint | +0.195 | [+0.161, +0.229] | 5/5 |
| tergra_no_change_prior | +0.186 | [+0.113, +0.258] | 5/5 |
| tergra_no_lexical | +0.031 | [+0.022, +0.040] | 5/5 |
| tergra_no_shift | +0.008 | [-0.012, +0.029] | 4/5 |
| tergra_no_temporal | -0.006 | [-0.041, +0.029] | 2/5 |

### 5.4 What the scale-up changed, and what it settles

* **The graph and the change prior do two different jobs.** Removing the graph drops
  R@5 from 0.94 to 0.41 — it decides *which events enter the list*. Removing both
  change-relative terms leaves R@10 = 1.00 and R@5 = 0.98 but collapses R@1 from 0.73
  to 0.40 and MRR by 0.186 [+0.113, +0.258], 5/5 seeds — it decides *the order*. A
  retrieval claim and a ranking claim must be kept apart in the write-up.
* **The single-component ablations in §3 were an insufficient basis, and the first
  reading of them was wrong.** §3 concluded that `temporal` and `shift` were inert
  because each leave-one-out ablation was within noise. They are partially redundant
  encodings of the same change-relative prior: either one alone can substitute, but
  not both. Recorded here because the same trap applies to every component added
  later — a new term needs a leave-pair-out check, not only leave-one-out.
* **Which of the two to keep, if pruning to one.** Not decidable from these data:
  `tergra_no_temporal` (+0.008 for removal) and `tergra_no_shift` (−0.006) are both
  inside the noise band. Keep both, or decide on a real corpus; do not pick on the
  strength of a 0.01 MRR difference.
* **The static-graph control separates "found" from "ordered".** `graph_community`
  reaches R@10 = 1.00 ± 0.00 — every reference event is retrieved — yet R@1 = 0.05 and
  MRR = 0.34 ± 0.01. Having a graph finds the right neighbourhood; only change-relative
  scoring puts the right event first.
* **The earlier `loc-MAE` caveat reverses in `tergra`'s favour at scale.** `tergra`
  attains 2.37 ± 0.57 d while localising 134/136 positives; `bm25` attains 2.66 ± 0.42 d
  while localising only 68. The narrower MAE is now on the worse method.
* **Reversal detection is unaffected by the graph.** macro-F1 is 0.79 ± 0.03 for every
  TERGRA variant because they share the changepoint head. The graph changes the
  *reading list*, not the *verdict*.
* **Retrieval baselines remain weak but not trivially so** (`bm25` macro-F1 0.57,
  `lsa_dense` 0.52): flat retrieval finds some topical events but ranks them poorly.

### 5.5 Held-out scene (40 queries per seed), mean ± SD over seeds

| method | macro-F1 | loc-MAE (d) | R@5 | MRR | localised |
|---|---|---|---|---|---|
| **tergra** | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.93 ± 0.03 | **0.87 ± 0.03** | 27/27 |
| tergra_no_change_prior | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.39 ± 0.05 | 0.69 ± 0.04 | 27/27 |
| tergra_no_graph | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.39 ± 0.07 | 0.33 ± 0.05 | 27/27 |
| tergra_no_changepoint | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.92 ± 0.07 | 0.68 ± 0.05 | 27/27 |
| tergra_no_temporal | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.99 ± 0.01 | 0.90 ± 0.04 | 27/27 |
| tergra_no_shift | 0.74 ± 0.06 | 3.47 ± 1.31 | 0.91 ± 0.05 | 0.82 ± 0.04 | 27/27 |
| graph_community | 0.22 ± 0.09 | 13.21 ± 4.13 | 0.78 ± 0.11 | 0.30 ± 0.03 | 6/27 |
| lsa_dense | 0.48 ± 0.13 | 2.67 ± 2.06 | 0.47 ± 0.12 | 0.29 ± 0.04 | 11/27 |
| bm25 | 0.50 ± 0.05 | 2.68 ± 1.98 | 0.57 ± 0.09 | 0.29 ± 0.04 | 12/27 |

The held-out scene reproduces the ordering with wider SDs (40 queries per seed), and
`tergra_no_shift`/`tergra_no_temporal` stay within noise of the full model. The one
place the test scene differs is that `tergra_no_shift` costs +0.044 MRR
([+0.018, +0.070]), i.e. the shift term is mildly *harmful* there — still not a
contribution.

### 5.6 Cost per query (measured)

Every `kgor run` writes `cost.json` next to `metrics.json`; `scripts/cost_table.py`
aggregates them into `results/multiseed/cost_all.md`. Nothing is modelled or priced.

| method | ms/query (mean) | ms/query (p95) | queries/s | candidates | text tokens read | tokens returned |
|---|---|---|---|---|---|---|
| `tergra` | 107 ± 7 | 121 ± 8 | 9.3 | 1,541 ± 15 | 21,176 ± 259 | 140 ± 2 |
| `tergra_no_change_prior` | 116 ± 8 | 128 ± 13 | 8.7 | 1,541 ± 15 | 21,176 ± 259 | 148 ± 1 |
| `graph_community` | 39 ± 3 | 44 ± 5 | 25.8 | 1,541 ± 15 | 21,176 ± 259 | 137 ± 1 |
| `lsa_dense` | 43 ± 4 | 48 ± 5 | 23.0 | 1,541 ± 15 | 21,176 ± 259 | 158 ± 1 |
| `bm25` | 72 ± 3 | 78 ± 4 | 13.8 | 1,541 ± 15 | 21,176 ± 259 | 151 ± 1 |
| `recent` | 37 ± 5 | 41 ± 2 | 26.8 | 1,541 ± 15 | 21,176 ± 259 | 135 ± 1 |

Environment: one core of the delivery laptop, 4 GB RAM, Python 3.11, no GPU, no
network. Peak RSS 770 MB with the 130,950-node / 338,435-edge graph (54 MB pickle);
graph construction itself takes 15 s and peaks at 858 MB, and is done once per corpus.

How to read it:

* **"tokens" are whitespace tokens of event text**, not API-billed tokens. `tergra`
  scores 21,176 tokens of candidate text per query *lexically* (BM25 over an in-memory
  index) and returns 140 tokens. A downstream reader therefore sees **0.7 %** of the
  material the retriever touched. That ratio is the low-compute argument; the
  milliseconds are not.
* **A model-based pipeline reading the same pool would need ≥ 21k prompt tokens per
  query** before any reasoning; this pipeline needs none. The comparison is arithmetic
  on measured text, not a benchmark of anyone else's system.
* **The graph costs ~2.4x the latency of recency order** (107 ms vs 37 ms) and buys
  +0.543 MRR. On this corpus that is a good trade; on a corpus with a much larger graph
  the BFS is the part to optimise (it is Python-level, `graph/builder.py`).
* **Cost differences between TERGRA variants are inside noise** (±10 ms), so no ablation
  can be justified or rejected on speed here.

## 6. Reproducibility checks performed

| Check | Command | Result |
|---|---|---|
| full-suite tests | `python3 -m pytest tests -q` | 33 passed |
| end-to-end smoke | `kgor verify --config configs/default.yaml --workdir cache/verify` | ok |
| determinism | re-run `tergra` on `all`, diff `metrics.json` | identical |
| gold isolation | `test_methods_do_not_read_gold` | ranking bit-identical under corrupted gold |
| cutoff binding | `results/audit.json` | 27,168 nodes blocked by the cutoff (48-query corpus); 45.6k-47.0k across the five scaled seeds |
| per-seed leakage audit | `kgor audit` on each `data/multiseed/seed_*` | 0 candidate and 0 edge violations in all 5 seeds (§5.1) |
| paired CI computation | `scripts/aggregate_multiseed.py` on 5 seeds | reproducible from `results/multiseed/seed_*/all/*/metrics.json` |
| cost measurement | every `kgor run` writes `cost.json`; `scripts/cost_table.py` | latency, candidates, text read/returned and peak RSS for 12 methods x 5 seeds (§5.6) |
| component diagnosis | `python3 scripts/diagnose_components.py` | graph term non-zero for 0.5 % of candidates; shift for 73 %; ranking reshuffles in the tail only |
| split ordering | `kgor audit` | `temporal_order: ok` |

Reproduction of the whole file:

```bash
bash scripts/reproduce.sh          # generate → graph → audit → tune → run(all) → run(test) → run(tuned)
bash scripts/multiseed.sh          # 5 seeds × (generate → graph → run all → run test), ~25 min
python3 scripts/aggregate_multiseed.py
```

---

## 7. Not done, and why

| Not done | Reason | What it blocks |
|---|---|---|
| A *second* real corpus, and any human annotation | time/licence/annotator budget | external validity beyond Wikipedia AfD; §9 is a single-genre run |
| Human-verified reversal times | the §9 labels come from a rule, not annotators | claims about localisation accuracy levels |
| Neural dense retriever | model weights not bundled; offline environment | a fair "dense" comparison |
| LinearRAG / AGRAG / LLM-Reader baselines | need LLM calls or GPU; input contract differs | any SOTA claim |
| Human-verified label subset + κ | costs 2–3 person-days of annotation | claims that reference labels are *correct* |

---

## 8. Suggested next order of work

Steps 1-2 of the original plan are done (§5): 200 queries, 5 seeds, paired CIs, plus a
measured cost table (§5.6) and the leave-pair-out ablation (§5.4).

1. **Port one real corpus** (RumourEval/PHEME schema → `docs/DATA_FORMAT.md` §7) and run
   the same commands. This is now the only thing standing between the repository and a
   defensible empirical claim. Expect evidence metrics to collapse; the interesting
   question is whether the *ordering* contribution of the change prior survives.
2. **Re-check the leave-one-out trap on the real corpus.** `temporal` and `shift` are
   mutually substituting on synthetic data; on real data one of them may carry all the
   signal, which would be a cleaner story and a smaller method.
3. **200-300 double-annotated queries with κ**, then replace "labels derived from a
   latent simulator" with "human-verified".
4. **Decide the framing for `loc-MAE`.** Either report it jointly with coverage
   (`n_localised`) in the paper or drop it; as a standalone number it invites an
   unfair comparison, as §5.4 shows.
5. **Only after 1-4**: add LinearRAG and one KG-RAG baseline, and write the comparison
   section.
## 9. Real corpus: Wikipedia Articles for Deletion (partial)

First real-data run. 400 discussions (11,203 events, 5,520 votes), 250 with a
majority flip and 150 without, built with `kgor import-afd` (mapping in
`docs/DATA_FORMAT.md` §7.1). Leakage audit: 0 candidate-scope violations, 0
future-edge violations over 175k+ candidates.

```bash
kgor import-afd --src <unpacked corpus> --out data/afd --max-discussions 400
kgor audit   --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl
kgor run     --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl \
             --methods all --scene all --run-name afd2
```

| method | macro-F1 | acc | loc-MAE (d) | localised |
|---|---|---|---|---|
| bm25 | **0.549** | 0.557 | 2.48 | 92 / 250 |
| lsa_dense | 0.537 | 0.552 | 2.14 | 95 / 250 |
| graph_community | 0.443 | 0.527 | 2.40 | 66 / 250 |
| tergra | 0.259 | 0.403 | 4.64 | 14 / 250 |
| recent | 0.178 | 0.365 | -- | 0 / 250 |

### 9.1 The reversal head — not the graph — is the transfer bottleneck

Every TERGRA variant produces *identical* numbers (0.259 / 4.64 / 14). The graph,
the change prior and the lexical term are irrelevant here because the detector
abstains on 94 % of the positives: with ~14 votes spread over ~3 weeks and 3-day
bins requiring 4 observations, most bins are empty and `detect_changepoint`
returns `None`, so the method emits "none" and never localises.

Sensitivity check (tergra only, `--set changepoint.min_bin_obs=1`):

| bin width | macro-F1 | loc-MAE |
|---|---|---|
| 3 d (default) | 0.259 | 4.64 |
| 7 d | 0.196 | 17.43 |
| 14 d | 0.182 | -- (abstains on everything) |

Widening the bins does not rescue it: the stance series is discrete (±1 per vote),
so a bin mean over 1-3 votes is dominated by turnout, not by opinion. The BIC
detector was calibrated on dense series (dozens of observations per bin) and does
not transfer to sparse vote counts. A count-aware detector (CUSUM on the vote
balance, or a Bayesian online changepoint model on Bernoulli draws) is the
concrete fix; this is why the next-steps list puts the real corpus before any
further scoring work.

### 9.2 The baselines are genuinely doing something

Corrected after reading the confusion matrices (an earlier draft of this section
claimed the baselines simply predicted a reversal every time; they do not):

| method | true none → predicted none | true flip → predicted flip | macro-F1 |
|---|---|---|---|
| bm25 | 133 / 150 | 90 / 250 | 0.549 |
| lsa_dense | -- | -- | 0.537 |
| tergra | 147 / 150 | **14 / 250** | 0.259 |

Always predicting the largest class scores 0.215 macro-F1, so `bm25`'s 0.549 is
well above the base rate: it abstains on most non-reversals *and* catches a third
of the reversals. TERGRA abstains on 236 of 250 positives. The gap between them is
therefore almost entirely an abstention/allocation effect produced by the binning
constraint (§9.1), not a ranking effect — which is exactly why the detector, not
the scorer, is the next thing to fix.

The comparison is still provisional: the labels are rule-derived, and a rule that
bm25's local stance-gap heuristic happens to satisfy is not evidence that bm25
would do well under human labels.

### 9.3 What cannot be claimed from this corpus

* **Attribution is not evaluated.** No reference evidence exists; R@k, MRR and
  nDCG are `NaN` by design (the evaluator skips queries with empty gold evidence).
* **The labels are rule-derived** from the same vote series the detector sees
  (early-30 % vs late-30 %, not human judgement), so these are weak-label numbers.
* **`available_at` is assumed** equal to the revision timestamp; the corpus cannot
  test ingestion latency.
* **One corpus, one community, one genre** (English Wikipedia deletion debates).
  Nothing here transfers automatically to social-media opinion dynamics.

