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

---

## Status at a glance

| Item | State |
|---|---|
| Core implementation | **complete** — schema, TEKG, leakage control, 5 baselines, TERGRA, 5 ablations, evaluator, CLI |
| Minimal end-to-end flow | **verified** — `kgor verify`, 31 tests, full 48-query run on CPU |
| Real-data experiment | **not done** — no redistributable real corpus is bundled; adapters are defined but untested |
| Research effect validated | **no** — every number below comes from a *synthetic* corpus with a known latent process |

Runs ~3 minutes end to end on a laptop CPU, no GPU, no network, no API calls.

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

## Headline numbers (synthetic corpus, 48 queries, CPU)

Full table in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). `all` scene:

| method | macro-F1 | loc-MAE (d) | R@5 | MRR |
|---|---|---|---|---|
| **tergra** | 0.837 | 2.31 | **1.000** | **0.923** |
| tergra_no_graph | 0.837 | 2.31 | 0.696 | 0.475 |
| tergra_no_changepoint | 0.837 | 2.31 | 0.982 | 0.661 |
| graph_community | 0.281 | 12.94 | 0.714 | 0.340 |
| lsa_dense | 0.521 | 1.87 | 0.429 | 0.285 |
| bm25 | 0.661 | 1.34 | 0.179 | 0.161 |
| recent | 0.198 | 20.03 | 0.000 | 0.000 |

Reading these honestly:

- The **graph component is the single largest contributor** (−0.45 MRR when removed);
  conditioning on the changepoint is second (−0.26 MRR).
- The **`shift` component contributes nothing** (identical to full). It is kept
  because it is part of the stated design and because a null result is a result;
  do not describe it as a contribution.
- `loc-MAE` is only defined on queries a method actually localises, so `bm25`'s
  smaller MAE is measured on a much easier, much smaller subset (26 of 28 positives vs 13 of 28).
  It is not a win.
- These are **synthetic** numbers. They validate plumbing and relative behaviour,
  not real-world effectiveness.

---

## Repository layout

```
src/kgor/
  schema.py          dataclasses + validation (three timestamps, gold, corpus)
  changepoint.py     binned series + penalised binary segmentation (labels & head)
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
configs/             default.yaml, tiny.yaml, example.yaml
data/example/        ~250 KB committed sample corpus
docs/                task definition, design, data format, baselines, experiments
tests/               31 tests (metrics, changepoints, leakage, graph, end-to-end)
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
