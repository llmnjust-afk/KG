# Handoff for the original benchmark

This snapshot covers the synthetic benchmark and the first Wikipedia pilot.
For the subsequent AfD studies, see the [AfD guide](AFD.md). The original
benchmark setup is in section 5.

Last commit: see `git log -1`. Branch: `main`. Protocol version: `0.1.0`.

---

## 1. What the project is

`kgor` answers one question per query: given an opinion **subject**, an **object** and
a time window, did the aggregate stance reverse, when, and **which events should be
read first**. Output is a *relevance-ranked* reading list with a component
decomposition — never a causal claim. See `TASK_DEFINITION.md` §1 for the wording
rules the code and docs enforce.

## 2. Where it stands

| Level | State |
|---|---|
| Core implementation | complete — schema, temporal event graph, leakage control, 5 baselines, TERGRA, 6 ablations, evaluator, cost measurement, CLI |
| Minimal flow | verified — 36 tests, `kgor verify` |
| Synthetic experiment | done — 200 queries × 5 seeds × 12 methods, paired 95 % CIs |
| Real-data experiment | partial — one corpus (Wikipedia AfD), detection/localisation only, attribution **not** evaluable |
| Research effect validated | **no** — synthetic numbers are generator-defined; real numbers are weak-label |

### Headline numbers (synthetic, 200 queries × 5 seeds, mean ± SD)

| method | macro-F1 | R@1 | R@5 | MRR |
|---|---|---|---|---|
| tergra | 0.79 ± 0.03 | 0.73 ± 0.07 | 0.94 ± 0.02 | 0.88 ± 0.04 |
| − change prior (temporal + shift) | 0.79 ± 0.03 | 0.40 ± 0.04 | 0.98 ± 0.01 | 0.69 ± 0.03 |
| − graph | 0.79 ± 0.03 | 0.21 ± 0.03 | 0.41 ± 0.04 | 0.33 ± 0.03 |
| − changepoint conditioning | 0.79 ± 0.03 | 0.39 ± 0.05 | 0.95 ± 0.02 | 0.68 ± 0.03 |
| graph_community (static graph) | 0.34 ± 0.03 | 0.05 ± 0.01 | 0.85 ± 0.03 | 0.34 ± 0.01 |
| bm25 | 0.57 ± 0.04 | 0.09 ± 0.02 | 0.59 ± 0.03 | 0.31 ± 0.02 |

Mechanism, as currently understood: **graph decides what enters the list** (R@5),
**change-relative scoring decides the order** (R@1), **a static graph finds but cannot
order** (R@10 = 1.00, R@1 = 0.05).

### Real corpus (Wikipedia Articles for Deletion, 400 discussions)

bm25 0.549, lsa 0.537, graph_community 0.443, **tergra 0.259**, recent 0.178 macro-F1;
tergra localises 14 of 250 positives.

## 3. The two findings that must not be lost

1. **Leave-one-out is not a necessity test.** `temporal` and `shift` are each
   individually removable inside the noise band, but removing both costs 0.186 MRR and
   halves R@1. They are redundant encodings of one prior. Any future component needs a
   leave-pair-out check. Recorded in `DESIGN.md` §4.8 with a regression test
   (`test_two_way_ablation_moves_ranking`).
2. **The reversal head, not the graph, is the transfer bottleneck.** On real vote
   series the BIC detector abstains on 94 % of positives: ~14 votes over 3 weeks cannot
   fill 3-day bins that require 4 observations. Widening the bins does not help
   (7 d → 0.196, 14 d → abstains). See `EXPERIMENTS.md` §9.1.

## 4. What is NOT established

* Attribution quality on any real corpus — no corpus in hand annotates *which argument
  changed which mind*. On AfD, `gold.evidence_event_ids` is empty and the attribution
  metrics are `NaN` by design, not zero.
* Real-data reversal labels are rule-derived (early-30 % vs late-30 % vote balance),
  not human annotation.
* All synthetic numbers come from a generator whose latent process defines the gold
  labels. They validate plumbing and relative behaviour, not effectiveness.
* No neural retriever, no LLM reader, no GraphRAG-family baseline (compute/contract
  constraints; cost stated in `BASELINES.md` §4).

## 5. Resuming

```bash
git clone https://github.com/llmnjust-afk/KG.git && cd KG
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python3 -m pytest tests -q          # expect 36 passed
kgor verify --config configs/default.yaml --workdir cache/verify

bash scripts/reproduce.sh           # 48-query tables   (~4 min, CPU)
bash scripts/multiseed.sh           # 5 seeds, 200 q    (~30 min, CPU)
python3 scripts/aggregate_multiseed.py
python3 scripts/cost_table.py

bash scripts/fetch_afd.sh           # real corpus, one download (~384 MB), then offline
kgor audit --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl
kgor run   --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl \
           --methods all --scene all --run-name afd2
```

Environment used: Python 3.11, numpy/scipy/networkx/scikit-learn/pytest, CPU only,
4 GB RAM (peak RSS 0.86 GB at 200 queries). No GPU is required anywhere.

Wall-clock reference: 48-query pipeline 3-4 min; 200-query × 5 seeds ≈ 30 min;
AfD 400 discussions ≈ 4.5 min; cost ≈ 107 ms/query for `tergra`.

## 6. Next three experiments, in order

The full protocol, acceptance and kill criteria are in [`NEXT-STEPS.md`](NEXT-STEPS.md);
the summary below is the index.

1. **Count-aware changepoint.** Replace/augment BIC with CUSUM on the vote balance or a
   Bayesian online changepoint model on Bernoulli draws. Same corpus, same protocol;
   success = abstention rate falls and localisation MAE beats the 4.64 d baseline.
   This is the only hard blocker.
2. **Re-run the leave-pair-out on real data.** If one of `temporal`/`shift` carries all
   the signal there, the method gets smaller and the story cleaner.
3. **Evidence annotation.** 200-300 double-annotated queries with κ, or a corpus with
   an explicit "who convinced whom" structure. Until then, no attribution claim.

## 7. Map of the repository

| Path | What it is |
|---|---|
| `docs/TASK_DEFINITION.md` | frozen task spec, definitions, what is claimed |
| `docs/DESIGN.md` | module contracts + every engineering decision, incl. §4.8 |
| `docs/DATA_FORMAT.md` | field-by-field format; §7.1 real-corpus mapping |
| `docs/BASELINES.md` | baselines, what each control isolates, what is missing |
| `docs/EXPERIMENTS.md` | every run: §3-4 (48 q), §5 (5 seeds + cost), §9 (real) |
| `results/multiseed/` | aggregate tables, per-seed metrics, cost tables, audits |
| `results/afd2/`, `results/afd_bin*/` | real-corpus runs and the binning sensitivity |
| `scripts/` | reproduce, multiseed, aggregate, cost table, diagnosis, fetch_afd |

Not in the repository, on purpose: `data/afd/`, `raw/` (licence + size),
`data/synthetic/`, `cache/`, `results/**/predictions.jsonl` (regenerable).
