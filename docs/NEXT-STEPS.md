# Next steps — ordered, with acceptance criteria

Companion to `HANDOFF.md`. That file says where things stand; this one says what to do
next, in what order, and how we will know whether it worked.

Status of the blocker in one line: on real vote data the changepoint head abstains on
**236 of 250** positive queries, so the method never gets to rank anything.

---

## P0 — Count-aware changepoint (the only hard blocker)

**Hypothesis.** The BIC segmentation in `src/kgor/changepoint.py` assumes a dense
series. On Articles-for-Deletion each query has ~14 votes spread over ~3 weeks; with
`bin_days: 3` and `changepoint.min_bin_obs: 4` most bins are empty, `detect_changepoint`
returns `None`, and the method answers "none". A detector that works directly on the
discrete vote sequence should abstain far less without becoming a coin flip.

**Evidence it is the head, not the scorer.** Every TERGRA variant scores identically on
the real corpus (0.259 F1 / 4.64 d / 14 of 250), including the ones that remove the
graph, the change prior, the lexical term, and changepoint conditioning itself. When all
ablations co-move, the shared component is the cause, and the shared component is the
detector. `EXPERIMENTS.md` §9.1-9.2.

### Design

Add two detectors behind one switch; keep BIC as the default until one passes.

```yaml
changepoint:
  method: bic            # bic | cusum | bocpd  (default stays bic until P0 passes)
  min_segment_votes: 5   # cusum/bocpd: both sides must have this many votes
```

* **`cusum`** — map each vote to `s_i ∈ {+1, -1}` (delete / keep), form the cumulative
  balance `S_k`, and pick the split that maximises the deviation from the chord,
  `k* = argmax_k |S_k - (k/n)·S_n|`. Label = sign of the mean before vs after `k*`,
  `none` if either side has fewer than `min_segment_votes` or the gap is below
  `min_delta`. Ten lines of numpy, no fitting, deterministic.
* **`bocpd`** — Bernoulli(delete) with a constant hazard `1/expected_run_length`;
  maintain the run-length posterior; the flip is the mode of the changepoint
  posterior. Slower (`O(n²)` per query, n ≈ 15, so irrelevant) but gives a confidence.

Both must be selected only by the `changepoint.method` key, and both must return the
same `ChangePoint` object so `label_from_delta`, `_reference_time` and every method keep
working unchanged.

### Protocol

| | |
|---|---|
| data | `bash scripts/fetch_afd.sh`, then the same 400 discussions, same splits |
| evaluation | `kgor audit` must stay at 0 violations; `kgor run --methods all --scene all` |
| secondary | the 48-query and 200-query × 5-seed synthetic suites must not regress |

```bash
bash scripts/fetch_afd.sh
kgor run --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl \
         --methods all --scene all --run-name afd_cusum --set changepoint.method=cusum
bash scripts/multiseed.sh && python3 scripts/aggregate_multiseed.py   # regression check
```

### Acceptance (all four, otherwise the experiment failed)

1. Abstention on positives falls from **94 % to ≤ 25 %**.
2. Real-corpus macro-F1 **≥ 0.45** (current 0.259; trivial always-largest-class 0.215;
   bm25 0.549 is the reference to beat, not a ceiling).
3. Localisation MAE on the queries it does answer **≤ 3.5 d** (current 4.64, median 3.05).
4. Synthetic regression: macro-F1 within **0.02** and MRR within **0.03** of the
   committed 5-seed numbers (0.79 / 0.88).

### Kill criteria

If no configuration reaches ≤ 25 % abstention *and* F1 ≥ 0.45, stop tuning. The
conclusion then becomes "vote counts alone do not identify the flip in this corpus" and
the project moves to a corpus with explicit persuasion structure (P2) instead of more
detector variants. Write that conclusion down before trying a fourth detector.

### Traps to avoid

* **Do not regenerate the gold labels with the new detector.** The reference rule
  (early-30 % vs late-30 % balance) must stay independent, or every number becomes
  tautological. This is the same mistake that `DESIGN.md` §4.4 records for the
  synthetic labels.
* **Do not tune `min_delta` on the test split.** The AfD corpus has no train/val/test
  for weights, but the detector threshold is a parameter: fix it on a held-out slice of
  discussions, or report the full sensitivity curve and pick nothing.
* **Do not report the base rate as a result.** Always print the trivial baseline
  (0.215) beside the method.

### Files

`src/kgor/changepoint.py` (new `detect_cusum`, `detect_bocpd`, dispatch),
`src/kgor/config.py` (defaults), `tests/test_changepoint.py` (synthetic series with a
known flip at a known index, sparse and dense, plus a no-flip case), `docs/EXPERIMENTS.md`
(new §9.4).

Estimated effort: 2-3 h implementation and tests, ~5 min per AfD run, ~30 min for the
synthetic regression sweep.

---

## P1 — Re-run the leave-pair-out on real data

Only meaningful once P0 stops abstaining. On synthetic data `temporal` and `shift` are
mutually substitutable but jointly necessary (`DESIGN.md` §4.8). On real vote series the
two may not be redundant at all, in which case the method gets smaller and the story
cleaner. Run `tergra`, `tergra_no_temporal`, `tergra_no_shift`, `tergra_no_change_prior`
on AfD and compare against the synthetic pattern. Effort: one run, ~5 min.

---

## P1 — Second real corpus (structural variety)

One genre is not evidence of transfer. The cheapest addition is another ConvoKit corpus
with explicit stance and timestamps; the adapter in `src/kgor/data/afd.py` is the
template (map votes to ±1, thread text to events). Report per-corpus, never pooled.

---

## P2 — Evidence annotation (the only route to an attribution claim)

No corpus in hand says *which argument changed which mind*. Two options, both larger
than everything above:

1. Annotate 200-300 queries from a corpus we already have: two annotators, a written
   codebook, Cohen's κ reported, disagreements adjudicated. Cost: 2-3 person-days.
2. Switch to a corpus with persuasion structure built in (reply-level "you convinced
   me" signals). Cost: a new adapter plus a new label definition.

Until one of these exists, no sentence in the paper may claim attribution quality on
real data. `EXPERIMENTS.md` §9.3 lists the exact wording that is currently off-limits.

---

## Sequencing and cost

| Step | Depends on | Wall clock | Blocks |
|---|---|---|---|
| P0 detector | nothing | 3 h + 40 min compute | every real-data claim |
| P1 leave-pair-out | P0 | 5 min | the method's final shape |
| P1 second corpus | P0 recommended | 1 day (adapter) | external validity |
| P2 annotation | P0, P1 | 2-3 person-days | attribution claims |

## Definition of done for the next paper claim

A claim is writable only when: the detector meets the P0 criteria, the numbers come from
≥ 2 corpora, labels are either human-verified or the text explicitly says "rule-derived",
attribution metrics are reported only where reference evidence exists, and the trivial
baseline is printed next to every headline number.

## Open questions to settle before writing

1. Is the unit of analysis a discussion, a topic, or a (subject, object) pair? The real
   corpus forced "discussion", the synthetic corpus assumed "(subject, object)"; the
   paper needs one.
2. Does the task have negatives at all in the intended application? If every real query
   is a reversal, macro-F1 is the wrong headline metric and localisation should lead.
3. Is `loc-MAE` reported with coverage, or dropped? `EXPERIMENTS.md` §5.4 shows how it
   misleads when coverage differs across methods.
