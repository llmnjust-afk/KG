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
31 passed in 5.77s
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
* **`temporal` helps modestly** (−0.072 MRR when removed) but is not the driver.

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

## 5. Reproducibility checks performed

| Check | Command | Result |
|---|---|---|
| full-suite tests | `python3 -m pytest tests -q` | 31 passed |
| end-to-end smoke | `kgor verify --config configs/default.yaml --workdir cache/verify` | ok |
| determinism | re-run `tergra` on `all`, diff `metrics.json` | identical |
| gold isolation | `test_methods_do_not_read_gold` | ranking bit-identical under corrupted gold |
| cutoff binding | `results/audit.json` | 27,168 nodes blocked by the cutoff |
| split ordering | `kgor audit` | `temporal_order: ok` |

Reproduction of the whole file:

```bash
bash scripts/reproduce.sh          # generate → graph → audit → tune → run(all) → run(test) → run(tuned)
```

---

## 6. Not done, and why

| Not done | Reason | What it blocks |
|---|---|---|
| Any real corpus run | no redistributable corpus bundled; adapters specified but untested | every external-validity claim |
| Neural dense retriever | model weights not bundled; offline environment | a fair "dense" comparison |
| LinearRAG / AGRAG / LLM-Reader baselines | need LLM calls or GPU; input contract differs | any SOTA claim |
| Human-verified label subset + κ | costs 2–3 person-days of annotation | claims that reference labels are *correct* |
| Token / wall-clock cost table | not yet instrumented | the low-compute selling point |
| Multi-seed variance | 48-query corpus, single seed | confidence in 1–2 query differences |

---

## 7. Suggested next order of work

1. **Scale the corpus to ≥ 200 queries** (`n_objects: 200`) and re-run §3–§4.
   Cost: ~3 min generation, ~2 min per method. Nothing else changes.
2. **Multi-seed sweep** (5 seeds) to attach variance to every table cell. ~30 min CPU.
3. **Add the cost table** (tokens/query, latency, bytes retrieved) — this is the
   evidence for the low-compute claim that motivated the whole design.
4. **Port one real corpus** (RumourEval/PHEME schema → `docs/DATA_FORMAT.md` §7) and
   run the same commands. Expect the evidence metrics to collapse; that is the
   interesting result.
5. **200–300 double-annotated queries** with κ, then and only then replace
   "reference labels derived from a latent simulator" with "human-verified".
6. **Only after 1–5**: add LinearRAG and one KG-RAG baseline, and write the paper's
   comparison section.
