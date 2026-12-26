# kgor — Temporal Event Knowledge Graphs for Opinion Reversal Attribution

Reference implementation for the ACL-style task defined in
[`docs/TASK_DEFINITION.md`](docs/TASK_DEFINITION.md):

> Given an **opinion subject**, an **opinion object** and a **time window**, decide
> whether the subject's aggregate stance reversed, localise the reversal in time,
> and rank event nodes of a temporal knowledge graph as the evidence an analyst
> should read first.

Two things are deliberately separated everywhere in this repository:

| We claim | We do **not** claim |
|---|---|
| **relevant-event localisation** — which events are temporally and structurally adjacent to the shift | **causal attribution** — that event `e` caused the shift |
| **explanatory attribution** as a ranked reading list with a score decomposition | that the ranking is a complete justification |

Metric names, output fields and the CLI epilogue all say *relevance*, never
*effect*. See `docs/TASK_DEFINITION.md` §1 for why this matters and how it is enforced.

**Wikipedia Articles for Deletion (AfD).** Run `python3 scripts/afd_acl_display.py`
for an offline example of how ordering changes which evidence appears in the
first five positions. Run `python3 scripts/afd_acl_posthoc.py` to see when
changing just the fifth item helps one phase and hurts the other. The
[AfD guide](docs/AFD.md) explains the three studies, vote constraints,
assessor agreement, aggregate checks and required historical inputs.

**Original benchmark.** Read [`docs/HANDOFF.md`](docs/HANDOFF.md) first (state, findings that must
not be lost, resume commands), then [`docs/NEXT-STEPS.md`](docs/NEXT-STEPS.md) for the
ordered plan with acceptance criteria.

---

## Status at a glance

| Item | State |
|---|---|
| Core implementation | **complete** — schema, TEKG, leakage control, 5 baselines, TERGRA, 6 ablations, evaluator, per-query cost measurement, CLI |
| Minimal end-to-end flow | **verified** — `kgor verify`, core tests, full run on CPU |
| Initial real-data pilot | **partial** — Wikipedia AfD adapter shipped and run (400 discussions); reversal head collapses there, attribution not evaluable (no evidence labels). `EXPERIMENTS §9` |
| AfD follow-up studies | Detection, retrieval, blinded review, paired coverage checks and synthetic tests are in [the AfD guide](docs/AFD.md). Individual judgments stay outside this repository. |
| Multi-seed experiment | **done** — 200 queries x 5 seeds x 12 methods, paired 95% CIs, per-seed leakage audits |
| Cost measurement | **done** — latency, candidates, text read/returned, peak RSS recorded per method by `kgor run` |
| Research effect validated | **no** — every number below comes from a *synthetic* corpus with a known latent process |

48-query pipeline runs in ~3 minutes on a laptop CPU; the 5-seed 200-query sweep in
~25 minutes. No GPU, no network, no API calls. The real-corpus adapter is the one
exception for this benchmark. It downloads a public Wikipedia corpus once, then runs offline.
The optional AfD neural comparisons also require separately obtained model weights.

---

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 1. end-to-end smoke test in a scratch directory (~40 s)
kgor verify --config configs/default.yaml --workdir cache/verify

# 2. full pipeline on the 48-query synthetic corpus
kgor generate     --config configs/default.yaml --out data/synthetic
kgor build-graph  --config configs/default.yaml
kgor audit        --config configs/default.yaml > results/audit.json
kgor tune         --config configs/default.yaml --run-name main
kgor run          --config configs/default.yaml --methods all --scene all  --run-name main
kgor run          --config configs/default.yaml --methods all --scene test --run-name test_scene
```

`scripts/quickstart.sh` runs exactly the block above.

Multi-seed experiment (the numbers in the next section):

```bash
bash scripts/multiseed.sh              # 5 seeds x (generate, graph, all, test), ~4.5 min each
python3 scripts/aggregate_multiseed.py # mean ± SD + paired 95% CIs -> results/multiseed/aggregate.md
```

### Run a single method or one ablation

```bash
kgor run --config configs/default.yaml --methods tergra              --run-name t
kgor run --config configs/default.yaml --methods bm25,lsa_dense      --run-name lex
kgor run --config configs/default.yaml --methods tergra_no_graph     --run-name ablate_graph
kgor run --config configs/default.yaml --methods all --scene test    --run-name test_only
```

Every knob can be overridden without editing source:

```bash
kgor run --config configs/default.yaml --methods tergra \
  --set method.weights.temporal=0.0 --set method.temporal.tau_days=15
```

---

## What the method actually is

**TERGRA** = changepoint detection + four interpretable scores + availability-bounded
graph traversal. Nothing is learned, so there is no train/test contamination through
model selection and the whole thing is CPU-only.

```
visible observations ──► changepoint τ  ──► temporal kernel around τ
        │                                   ▲
        └─► cited events ──► BFS in TEKG ────┤   graph proximity
                                              ├─► weighted sum ─► top-k events
      stance series ──► local pre/post gap ───┘   + evidence subgraph
```

| Component | Signal | Ablation flag |
|---|---|---|
| `temporal` | `exp(-|t_e - τ| / tau_days)` | `tergra_no_temporal` |
| `graph` | `1/(1+d)` from events the visible posts cite, + role bonus | `tergra_no_graph` |
| `shift` | local stance contrast across the event's own timestamp | `tergra_no_shift` |
| `lexical` | BM25 between query and event text | `tergra_no_lexical` |
| changepoint conditioning | score around `τ` instead of `window_end` | `tergra_no_changepoint` |
| availability cutoff | `available_at <= analysis_time` | `tergra_leaky` (audit only) |

---

## Headline numbers (synthetic corpus, 200 queries x 5 seeds, CPU)

Primary evidence: 5 independent seeds (13/29/47/71/97), each with its own corpus,
graph and 120/40/40 temporal split; 200 queries per seed, 136 carrying reference
evidence. Cells are mean ± SD across seeds; full tables, per-seed audits, paired
tests and costs are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) §5.

| method | macro-F1 | loc-MAE (d) | R@1 | R@5 | MRR |
|---|---|---|---|---|---|
| **tergra** | 0.79 ± 0.03 | 2.37 ± 0.57 | **0.73 ± 0.07** | 0.94 ± 0.02 | **0.88 ± 0.04** |
| tergra_no_change_prior *(both change-relative terms off)* | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.40 ± 0.04 | 0.98 ± 0.01 | 0.69 ± 0.03 |
| tergra_no_graph | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.21 ± 0.03 | 0.41 ± 0.04 | 0.33 ± 0.03 |
| tergra_no_changepoint | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.39 ± 0.05 | 0.95 ± 0.02 | 0.68 ± 0.03 |
| tergra_no_temporal | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.71 ± 0.05 | 0.99 ± 0.00 | 0.88 ± 0.02 |
| tergra_no_shift | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.73 ± 0.05 | 0.94 ± 0.03 | 0.87 ± 0.03 |
| tergra_no_lexical | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.72 ± 0.06 | 0.87 ± 0.03 | 0.84 ± 0.04 |
| graph_community | 0.34 ± 0.03 | 8.09 ± 1.59 | 0.05 ± 0.01 | 0.85 ± 0.03 | 0.34 ± 0.01 |
| lsa_dense | 0.52 ± 0.03 | 3.04 ± 0.41 | 0.11 ± 0.02 | 0.51 ± 0.03 | 0.29 ± 0.02 |
| bm25 | 0.57 ± 0.04 | 2.66 ± 0.42 | 0.09 ± 0.02 | 0.59 ± 0.03 | 0.31 ± 0.02 |
| changepoint_only | 0.79 ± 0.03 | 2.37 ± 0.57 | 0.01 ± 0.01 | 0.04 ± 0.02 | 0.03 ± 0.01 |
| recent | 0.15 ± 0.02 | 24.67 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

Paired MRR difference against `tergra` (same seed, same corpus; 95% CI over 5 seeds):

| comparison | ΔMRR | 95% CI | seeds where `tergra` wins |
|---|---|---|---|
| vs `tergra_no_graph` | +0.543 | [+0.476, +0.611] | 5/5 |
| vs `bm25` | +0.569 | [+0.500, +0.639] | 5/5 |
| vs `graph_community` | +0.533 | [+0.493, +0.573] | 5/5 |
| vs `tergra_no_changepoint` | +0.195 | [+0.161, +0.229] | 5/5 |
| vs `tergra_no_change_prior` | +0.186 | [+0.113, +0.258] | 5/5 |
| vs `tergra_no_lexical` | +0.031 | [+0.022, +0.040] | 5/5 |
| vs `tergra_no_shift` | +0.008 | [-0.012, +0.029] | 4/5 |
| vs `tergra_no_temporal` | -0.006 | [-0.041, +0.029] | 2/5 |

Reading these honestly:

- **Two different jobs, two different components.** `graph` decides *which events
  enter the reading list* (R@5 0.41 → 0.94, +0.543 MRR). The change-relative terms
  decide *their order*: switching both off leaves recall high (R@10 = 1.00) but drops
  R@1 from 0.73 to 0.40 and MRR by 0.186. Neither job alone is enough.
- **Leave-one-out would have misled us.** `temporal` and `shift` are each individually
  redundant (+0.008 / −0.006 MRR, CIs spanning zero) yet jointly load-bearing
  (+0.186 [+0.113, +0.258], 5/5 seeds). They are two encodings of the same
  change-relative prior, so one can substitute for the other but not for both.
  This is why `tergra_no_change_prior` exists and why single-component ablations are
  not sufficient evidence that a term is dead. (`docs/DESIGN.md` §4.8.)
- **A static graph is not enough.** `graph_community` reaches R@10 = 1.00 — it finds
  every reference event — with MRR 0.34 and R@1 0.05: found, not ordered.
- **macro-F1 is identical across all TERGRA variants by construction** (shared reversal
  head). The graph changes *what is ranked*, never *whether a reversal is detected*.
  Any paper text must keep those two claims separate.
- **`loc-MAE` is not comparable across families.** It is defined only on queries a
  method localises: `tergra` covers 134/136 positives, `bm25` 68, `lsa_dense` 60,
  `graph_community` 46. Lower MAE on a smaller, easier subset is not a win.
- These are **synthetic** numbers from a known latent process: they establish plumbing,
  relative behaviour and variance, not real-world effectiveness.

## Cost (measured, not modelled)

Per query, 200-query corpus, single laptop core, no GPU, no network
(`results/multiseed/cost_all.md`):

| method | ms/query | queries/s | text tokens read | tokens returned |
|---|---|---|---|---|
| **tergra** | 107 ± 7 | 9.3 | 21,176 | 140 |
| bm25 | 72 ± 3 | 13.8 | 21,176 | 151 |
| graph_community | 39 ± 3 | 25.8 | 21,176 | 137 |
| recent | 37 ± 5 | 26.8 | 21,176 | 135 |

Peak RSS 770 MB with a 130,950-node / 338,435-edge graph (54 MB pickle). "Tokens"
are whitespace tokens of event text, not API-billed tokens: `tergra` scores 21k tokens
of candidate text lexically and returns ~140 tokens per query, so a downstream reader
sees **0.7 %** of the material the retriever touched. That ratio, not the milliseconds,
is the low-compute argument.

---

## Repository layout

```
src/kgor/
  schema.py          dataclasses + validation (three timestamps, gold, corpus)
  changepoint.py     binned series + penalised binary segmentation (labels & head)
  afd_*.py           vote scans, stance cues, exact tests and temporal variants
  config.py          defaults, YAML, `--set` overrides
  run.py             shared runner, metrics assembly, validation-only tuning
  cli.py             generate / build-graph / audit / tune / run / verify / info
  data/
    io.py            JSONL read/write, corpus round-trip
    synth.py         latent-process generator (see DATA_FORMAT §6)
    splits.py        temporal split + leakage audits + gold-visibility report
  graph/
    builder.py       TEKG construction, temporal index, bounded BFS, cache
  methods/
    base.py          Attributor interface, prediction schema, BM25
    retrieval.py     recent / bm25 / lsa_dense / graph_community
    tergra.py        TERGRA + changepoint-only ablation
  eval/metrics.py    macro-F1, localisation MAE, R@k, MRR, nDCG, bootstrap CI
configs/             default.yaml (48 q), scale.yaml (200 q x 5 seeds), tiny.yaml, example.yaml
data/example/        ~250 KB committed sample corpus
docs/                task definition, design, data format, baselines, experiments
scripts/             benchmark runners, AfD experiments and aggregate checks
tests/               core benchmark tests and offline AfD fixtures
results/             summaries, audit, per-query tables, run logs
```

---

## Documentation map

| File | Contents |
|---|---|
| [`docs/TASK_DEFINITION.md`](docs/TASK_DEFINITION.md) | frozen task spec: unit of analysis, reversal rule, three timestamps, graph semantics, what is *not* claimed |
| [`docs/DESIGN.md`](docs/DESIGN.md) | architecture, module contracts, engineering decisions and their rationale, why no upstream code was copied |
| [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) | JSONL schema, how to plug a real corpus, what the synthetic generator plants |
| [`docs/BASELINES.md`](docs/BASELINES.md) | baseline definitions, adaptation, related work with DOIs |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | verified commands, full result tables, limitations, next steps |

## Licence

MIT — see [`LICENSE`](LICENSE). No third-party source code is vendored; see
`docs/DESIGN.md` §5 for the dependency and attribution policy.
