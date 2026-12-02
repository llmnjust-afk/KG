# Design

Companion to [`TASK_DEFINITION.md`](TASK_DEFINITION.md) (what the task *is*) and
[`DATA_FORMAT.md`](DATA_FORMAT.md) (what the files *look like*). This document
explains how the code is put together and **why each non-obvious choice was made**,
so a reviewer or a future contributor can disagree with a decision rather than
guess at it.

---

## 1. Scope

In scope: a single-query, retrospective attribution pipeline with a simulated
information boundary; deterministic, CPU-only, dependency-light.

Out of scope *for this round*, and marked as such wherever it surfaces:

| Out of scope | Why | Where it shows up |
|---|---|---|
| Online / streaming detection and latency | needs a different evaluation protocol (early detection curves) | `TASK_DEFINITION` §2 |
| Causal / counterfactual attribution | needs interventions or a causal graph; not available | `TASK_DEFINITION` §1 |
| Real-corpus experiments | no redistributable corpus bundled | `EXPERIMENTS` §7 |
| Neural encoders, LLM baselines | would require downloads/GPU/paid API | `BASELINES` §4 |
| Learned scoring weights | would need a training set large enough to justify it | this doc §4.5 |

---

## 2. Data flow

```
entities/events/observations/queries/gold  (JSONL)
        │
        ├─► Corpus.validate()          schema + referential integrity
        │
        ├─► build_graph()              TEKG: 3 node types, 7 edge types, per-edge availability
        │        └─► cache/graph.pkl   versioned pickle, refuses stale caches
        │
        ├─► temporal_split()           train/val/test ordered by analysis_time
        ├─► assert_candidate_scope()   no candidate outside [t_lo, window_end] or after cutoff
        ├─► assert_no_future_edges()   independent recomputation of bounded reachability
        └─► gold_visibility_report()   is the reference evidence even visible? (fairness check)

query ─► Attributor.predict()
             ├─ candidates()        shared pool, availability-bounded
             ├─ detect()            changepoint on visible stance series
             ├─ components          temporal / graph / shift / lexical
             └─ finalize()          top-k + evidence subgraph + diagnostics

 → results/<run>/<scene>/<method>/predictions.jsonl   (gitignored: large)
 → results/<run>/<scene>/<method>/metrics.json        (committed)
 → results/<run>/<scene>/<method>/per_query.csv       (committed)
 → results/<run>/summary.{json,md}                    (committed)
```

---

## 3. Module contracts

| Module | Contract | Must not |
|---|---|---|
| `schema.py` | dataclasses with `validate()`; ISO-8601 ⇄ aware UTC | do I/O or scoring |
| `changepoint.py` | pure functions over arrays; one detector used for **both** labels and predictions | read gold labels |
| `data/io.py` | JSONL ⇄ `Corpus`; writes a `manifest.json` | transform semantics |
| `data/synth.py` | deterministic given `seed`; returns `(Corpus, meta)` with latent impacts | leak impacts into the corpus files |
| `data/splits.py` | asserts the three invariants; returns audit dicts | silently pass on violation |
| `graph/builder.py` | TEKG + bounded BFS + cache with `GRAPH_VERSION` | return a node past `analysis_time` |
| `methods/base.py` | `fit(corpus, train_ids)` / `predict(corpus, query) -> Prediction` | touch `corpus.gold` |
| `methods/tergra.py` | weighted sum of named components, every weight ablatable | special-case a query id |
| `eval/metrics.py` | pure metric functions, NaN when undefined | impute a missing value |
| `run.py` | one runner for all methods; tuning touches val only | read test gold during tuning |

The `Attributor` interface is narrow on purpose: baselines and the proposed method
go through **identical** candidate generation, observation visibility and output
serialisation. If a baseline under-performs, it is because of its scoring function,
not because it was handed a worse search space.

---

## 4. Engineering decisions and their rationale

### 4.1 No graph database

76k nodes / 195k undirected edges (48-query corpus) or 131k nodes / 338k undirected
edges (200-query corpus) fit in a Python dict-of-dicts at 0.2 GB / 0.86 GB peak RSS
respectively — measured on a 4 GB CPU box, so the scaled corpus is the practical
ceiling for this representation. A Neo4j/NetworkX-only pipeline would add an install
step, a serialisation format and a query language, for no measurable gain at this
scale. `graph/builder.py` keeps a clean `neighbors()` API so swapping in a real
store later is localised.

*Cost:* traversal is Python-level; the full 11-method run takes ~35 s at 48 queries
and ~3.5 min at 200 queries. Acceptable for a research loop, not for production.

### 4.2 Three timestamps, and only one of them gates retrieval

`event_time`, `published_at`, `available_at` are separate fields. Retrieval is gated
on `available_at` **only**. The synthetic generator deliberately samples ingest lag,
so the gate is exercised: the audit reports
`nodes_only_reachable_if_timecut_disabled = 27,168`, i.e. disabling the gate would
open a large leak. Without a gate that actually binds, a "no leakage" claim is
untestable.

### 4.3 Bins are anchored to a global epoch, not to the query window

Early in development the bin grid started at `window_start`. Because synthetic query
windows are centred near the true changepoint, this made the detector land on the
planted time with suspicious regularity — a self-inflicted oracle. Anchoring the grid
at `GLOBAL_EPOCH` (2020-01-01) makes the best attainable localisation error up to one
bin width, which is what the reported `loc-MAE ≈ 2.3 d` with `bin_days = 3` reflects.
`tests/test_changepoint.py::test_bins_are_anchored_to_global_grid` locks this in.

### 4.4 One detector for labels and predictions — and its consequence

`derive_reversal` (labels) and `TERGRA.detect` (predictions) call the same routine.
This guarantees an ablation is a real ablation rather than a label mismatch.

It also means that for **synthetic** data the reversal head is *not* an independent
test of the detector — which is exactly why the shipped generator derives its gold
labels from the **planted latent state**, not from the detector
(`synthesis.gold_from: planted`). The detector is then a genuine predictor:
it agrees with the planted label on 81.2 % of queries, and its errors are visible in
`results/main/all/tergra/metrics.json → reversal_confusion`. Setting
`gold_from: detector` reproduces the tautological variant and is only useful for
debugging.

### 4.5 No learned weights

A learned scorer needs a training set large enough that the test split is not
implicitly used. At 48 queries (29 train) any fit would be dominated by variance.
Instead the defaults in `configs/default.yaml` were fixed **before the first run**
and are reported as "the proposed configuration". A validation-only grid search
exists (`kgor tune`) precisely so the difference can be inspected — and it is
instructive: the val-selected configuration transfers **worse** to the test scene
than the a-priori defaults (MRR 0.50 vs 0.86, `EXPERIMENTS` §4.3). That is reported,
not hidden, and was the argument for scaling the corpus before tuning anything. The
corpus has since been scaled to 200 queries x 5 seeds (`EXPERIMENTS` §5) but the
tuning sweep has deliberately *not* been re-run there: with a table of paired CIs in
hand, re-tuning only the a-priori defaults is the cheaper and more honest comparison.

### 4.6 Determinism over convenience

No `random` without a seeded `Generator`; no thread pools; no dict-iteration-order
dependence in scoring (ties break on `event_id`). Two consecutive full runs produce
byte-identical `metrics.json` (checked during delivery). This is what makes the
"same protocol" claim checkable.

### 4.7 JSONL instead of a binary corpus format

Every intermediate artefact is line-diffable and streamable. A real corpus adapter
is then a ~30-line mapping rather than a parser. Cost: 74k observations ≈ 26 MB on
disk, which is why the generated corpus is gitignored and regenerated by a command.

---

### 4.8 A component is rejected only by a leave-pair-out, not a leave-one-out

The four scored terms were shipped as designed, and the first multi-seed sweep
said `temporal` and `shift` were both inert: each leave-one-out ablation sat inside the
noise band (+0.008 and −0.006 MRR). The tempting conclusion — delete both, ship a
two-term method — is wrong. `tergra_no_change_prior` (both terms off) collapses MRR
from 0.88 to 0.69 and R@1 from 0.73 to 0.40, on 5/5 seeds, while *raising* R@5 and
R@10. The two terms are redundant encodings of the same signal: either can substitute
for the other, neither can substitute for both.

Two rules follow, and they are recorded here because they govern any component added
later. First, a component is only rejected when it is removed together with every other
component that could carry the same signal; leave-one-out is a redundancy test, not a
necessity test. Second, the ablation table must report at least one leave-pair-out when
two components are correlated, otherwise the nulls are uninterpretable.

The division of labour this exposed is the paper's actual mechanism claim: `graph`
controls *what enters the list* (R@5 0.94 vs 0.41 without it) and the change-relative
terms control *the order within it* (R@1 0.73 vs 0.40 without them). A static graph
finds the neighbourhood and cannot order it (`graph_community`: R@10 1.00, R@1 0.05).

## 5. Upstream code, licences and attribution

**No third-party source code is vendored in this repository.** That is a deliberate
choice, not an omission:

* The closest published implementations of graph-retrieval baselines (LinearRAG,
  AGRAG, GraphRAG-style community summarisation) assume an LLM for summarisation
  or extraction, Wikipedia-scale indices, or both. Running them here would mean
  either paid API calls or a GPU, contradicting the stated compute budget, and
  their input contract (multi-hop QA over documents) does not match
  subject–object–window stance attribution.
* Re-implementing the *comparison abstraction* (flat lexical retrieval, dense
  retrieval, static community retrieval) keeps the comparison honest and auditable
  inside one file, at the cost of being weaker than the published systems. That
  cost is stated explicitly in `BASELINES.md` §4 and must not be papered over when
  writing the paper.

Runtime dependencies (all permissively licensed, installed from PyPI, not vendored):

| Dependency | Version used | Licence | Role |
|---|---|---|---|
| numpy | 2.4.6 | BSD-3 | arrays |
| pandas | 3.0.6 | BSD-3 | *declared, currently unused by the pipeline* |
| scipy | 1.17.1 | BSD-3 | *declared, unused by the pipeline* |
| scikit-learn | 1.9.1 | BSD-3 | TF-IDF + truncated SVD (LSA baseline) |
| networkx | 3.6.1 | BSD-3 | label-propagation communities (graph_community baseline) |
| PyYAML | 6.0.3 | MIT | config |
| pytest | 9.2.0 | MIT | tests |

`pandas` and `scipy` are declared because the evaluation/reporting helpers are the
natural place to grow into them; if that does not happen they should be dropped
before the artefact is archived.

---

## 6. Known weaknesses (to be carried into the paper's limitations)

1. **Synthetic evidence is generator-defined.** Reference evidence equals "events
   whose latent influence at the reversal is ≥ 0.25", which is the causal structure
   of the simulator. Real evidence requires human judgement.
2. **`temporal` and `shift` are partly interchangeable.** Each can be removed with the
   ranking unchanged (`tergra_no_temporal` +0.008 MRR for removal, `tergra_no_shift`
   −0.006, both CIs spanning zero), but removing *both* costs 0.186 MRR
   ([+0.113, +0.258], 5/5 seeds) and drops R@1 from 0.73 to 0.40 while leaving
   R@10 = 1.00. They are two encodings of one change-relative prior. Consequence for
   framing: do not present them as two independent contributions, and do not cite a
   single-component ablation as proof that either is unnecessary (§4.8).
   Also: the graph changes *which events are ranked*, never *whether a reversal is
   detected* — macro-F1 is identical across TERGRA variants by construction because
   they share the changepoint head.
3. **The temporal kernel is fragile.** A narrow kernel around `τ` boosts temporally
   adjacent but inert events; this is measurable in `tergra_no_temporal` vs full.
4. **Localisation is coarse** by construction (`bin_days = 3`); sub-day claims are
   not supported.
5. **Small held-out scenes.** The 48-query corpus has a 9-query test scene; the scaled
   sweeps use 40 per seed. Per-seed CIs in `metrics.json` stay wide, which is why §5
   reports paired differences across seeds instead of single-scene deltas.
6. **No wall-clock or token-cost accounting yet.** The efficiency claim that
   motivated the low-compute design is not yet demonstrated; `predictions.jsonl`
   carries the per-query diagnostics needed to add it.
