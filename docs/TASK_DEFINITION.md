# Task Definition — Temporal Event Knowledge Graphs for Opinion Reversal Attribution

Status: **frozen for this implementation round** (2026-12-02). Any later change to a
definition marked *(core)* invalidates existing result files and must bump
`kgor.__version__` plus the config `protocol_version`.

---

## 1. What this task is, and what it is not

The system is given a stream of timestamped social-media style posts plus a
temporal event knowledge graph (TEKG) built only from material available up to a
cutoff. For a given **(opinion subject, opinion object, time window)** it must:

1. decide whether the subject's aggregate stance toward the object **reversed**
   inside the window, and in which direction;
2. **localise** the reversal in time (a changepoint, to a tolerance);
3. **attribute** the reversal by ranking event nodes of the TEKG as the evidence
   a human analyst should read first.

Three things are deliberately kept apart, because conflating them is the most
common way this literature over-claims:

| Notion | Question answered | Implemented here? |
|---|---|---|
| **Relevant-event localisation** | *Which events in this window are temporally and structurally adjacent to the shift?* | **Yes** — this is the ranking target. |
| **Explanatory attribution** | *Which retrieved events, if shown to an analyst, justify the reported shift?* | **Partially** — we emit an evidence subgraph and a per-event score decomposition, but we do **not** claim the justification is complete. |
| **Causal attribution** | *Would the shift have been smaller had event `e` not occurred?* | **No.** No intervention, no counterfactual, no randomisation. The paper must not use causal verbs. |

Consequences that are enforced in code and documentation:

* Metric names are `relevance_recall@k`, `mrr`, `ndcg@k`, **not** "causal
  recall".
* The output field is `attribution`, and its docstring says *relevance-ranked*.
* `docs/DESIGN.md` restates this boundary; the CLI prints it in `--help`.

---

## 2. Analysis unit *(core)*

The unit of analysis is a **query**, not a post and not a topic-global trend:

```
query = (subject_id, object_id, window_start, window_end, analysis_time)
```

* **Opinion subject** — the entity whose aggregate stance is being tracked.
  Always an `entity` node with `entity_type ∈ {group, organisation, public}`
  (e.g. `creators`, `platform_users`). A subject may own many posts; the task is
  about the *aggregate*, never about one author.
* **Opinion object** — the target the stance is about. Always an `entity` node
  with `entity_type ∈ {topic, policy, product, artwork, ...}` (e.g.
  `ai_generated_art`). One query has exactly one object.
* **Window** — `[window_start, window_end]`, inclusive, UTC. The reversal, if
  any, is asserted to fall inside this window.
* **Analysis time** — `analysis_time >= window_end`. It is the moment at which
  the analyst asks the question, and therefore the hard information cutoff.

A query is answered **once**; there is no incremental/streaming update in this
round. This makes the setting *retrospective attribution with a simulated
online information boundary*, which is the honest description: we retrofit an
availability cutoff so that no method can use hindsight, but we do not evaluate
latency or early detection.

---

## 3. What counts as a reversal *(core)*

Stance is ordinal on `{-1, 0, +1}` (against / neutral / in favour), observed per
post. For a query we aggregate the observations of `subject` about `object`
into fixed-width bins of `bin_days` days and take the bin mean `s_t`.

A **reversal** exists if, for some bin boundary `τ` strictly inside the window:

1. the mean stance before and after differ by at least `min_delta`
   (`|mean(s_{t<τ}) - mean(s_{t≥τ})| >= min_delta`), **and**
2. each side contains at least `min_bin_obs` observations, **and**
3. the change survives a penalised binary-segmentation test (see
   `src/kgor/changepoint.py`): the split must reduce within-segment squared
   error by more than `penalty * log(n) * sigma²`.

The label is the **direction of movement of the subject's stance**:

* `pos_to_neg` if `mean(after) - mean(before) <= -min_delta`
* `neg_to_pos` if `mean(after) - mean(before) >= +min_delta`
* `none` otherwise.

`τ` (bin start) is the **reference reversal time**. Localisation error is
`|predicted_time - reference_time|` in days.

### Supervision signal

Ground truth is **derived, not hand-annotated**: it is computed by the same
changepoint procedure from the *complete* observation series of the subject
about the object (including posts that arrive after `analysis_time`).

This is a deliberate, documented choice:

* It removes the 2–3 person-week annotation cost that would otherwise dominate
  the project, and it is the reason the pipeline can be run end-to-end today.
* It makes the label **reproducible and auditable** (`kgor audit-labels`
  re-derives it and checks idempotence).
* **Limitation:** because reference labels come from a detector, methods that
  use a *different* detector are compared against a detector's output, not
  against human judgement. The paper must report this, and the final round must
  add a 200-query human-verified subset with Cohen's κ before any claim that
  the labels are "correct". Until then every table says
  *"reference labels derived by change detection"*.

---

## 4. Three time stamps *(core)*

Every node and edge carries three distinct times. Conflating them is the main
source of leakage in this literature, so they are separate columns and are
validated:

| Field | Meaning | Used for |
|---|---|---|
| `event_time` | when the event happened in the world | temporal kernel, graph ordering, localisation |
| `published_at` | when the post/source describing it was published | display only |
| `available_at` | when the *system* could first have seen it (`>= published_at`) | **hard retrieval cutoff** |

Invariant enforced by `kgor.data.io.validate_corpus` and by
`tests/test_temporal_leakage.py`:

```
available_at <= analysis_time   for every node returned by any method
event_time    <= available_at   for every node
```

`available_at` models ingest/processing lag: an event can *happen* before the
window opens and still only become *known* inside it, and an event that happens
inside the window may become known after `analysis_time` — in which case it is
forbidden. The synthetic generator deliberately creates such cases so the
cutoff is exercised rather than assumed.

---

## 5. Graph semantics *(core)*

Nodes:

| Type | Payload |
|---|---|
| `event` | `event_id, event_time, available_at, event_type, text, keywords[], actor_ids[], object_ids[]` |
| `entity` | `entity_id, name, entity_type` |
| `observation` | `obs_id, author_id, object_id, stance∈{-1,0,1}, published_at, available_at, event_refs[]` |

Edges (all directed, all carrying `available_at = max(endpoint.available_at)`):

| Edge | Source → Target | Weight |
|---|---|---|
| `PARTICIPATES_AS_ACTOR` | event → entity | 1.0 |
| `PARTICIPATES_AS_OBJECT` | event → entity | 1.0 |
| `REFERENCES` | observation → event | 1.0 |
| `AUTHORED_BY` | observation → entity | 1.0 |
| `ABOUT` | observation → entity (object) | 1.0 |
| `PRECEDES` | event → event (same actor, time order, within `chain_gap_days`) | `exp(-Δt/chain_gap_days)` |
| `SHARES_ACTOR` | event → event (same actor set, non-adjacent) | 0.5 |

Why these edges: `PARTICIPATES_*` and `ABOUT` give graph proximity from a
candidate event to the opinion object/subject; `REFERENCES` connect the stance
series back to events, which is what makes attribution measurable at all;
`PRECEDES`/`SHARES_ACTOR` encode the narrative chain along which an analyst
would actually walk.

---

## 6. Inputs, outputs, candidate scope *(core)*

**Input**

* `entities.jsonl`, `events.jsonl`, `observations.jsonl`, `queries.jsonl`,
  `gold.jsonl` (schema in `docs/DATA_FORMAT.md`).
* The TEKG, built from the three node files with no access to `gold.jsonl`.

**Output** (`results/<run>/predictions.jsonl`), one row per query:

```json
{
  "query_id": "...",
  "method": "tergra",
  "reversal_label": "pos_to_neg",
  "reversal_time": "2026-03-11T00:00:00Z",
  "confidence": 0.73,
  "attribution": [
    {"rank": 1, "event_id": "ev_0042", "score": 0.81,
     "components": {"temporal": 0.9, "graph": 1.0, "shift": 0.6, "lexical": 0.4}}
  ],
  "evidence_subgraph": {"events": ["ev_0042"], "entities": ["..."], "observations": ["..."]}
}
```

**Candidate event scope.** For a query, candidates are events `e` with

```
window_start - lookback_days <= e.event_time <= window_end
and e.available_at <= analysis_time
```

`lookback_days` (default 14) exists because the event that triggers a reversal
frequently precedes the visible change in stance. Candidates are generated
identically for every method; methods differ only in scoring, never in the
candidate pool. `tests/test_candidate_scope.py` asserts the pool is
method-independent and respects both bounds.

**Evaluation targets.** (a) reversal label macro-F1 over
`{none, neg_to_pos, pos_to_neg}`, (b) localisation MAE in days over queries
where both reference and prediction are non-`none`, (c) evidence ranking:
`relevance_recall@{1,5,10}`, `mrr`, `ndcg@10` against `gold.evidence_event_ids`.

---

## 7. What is new relative to existing methods

Existing retrieval baselines rank events by text similarity
(`lexical`, `dense`) or by static graph community membership (`graph_community`).
They have no notion of a changepoint and no notion of information availability.

The proposed method, **TERGRA** (Temporal Event-graph Retrieval for reversal
Attribution), adds three mechanisms that are each independently ablatable:

1. **Availability-bounded candidate retrieval** — a shared primitive, but also
   an ablatable one: `ablate_timecut` disables the `available_at` filter and
   therefore leaks; it exists to *quantify* the leak, not to be a fair baseline.
2. **Changepoint-conditioned temporal kernel** — candidate scores are
   concentrated around the detected changepoint `τ` rather than around
   `analysis_time`. Ablation: `ablate_changepoint` (score around window end).
3. **Graph-proximity + stance-shift coupling** — an event scores higher when it
   sits close to the opinion object in the TEKG *and* its referencing
   observations show a pre/post stance gap. Ablations: `ablate_graph`,
   `ablate_shift`.

TERGRA is training-free: every mechanism is a deterministic scorer. There is no
learned parameter in this round, so there is no train/test contamination via
model selection, and the whole pipeline runs on CPU.

---

## 8. Assumptions that a reviewer could challenge

1. **Aggregate stance is a sufficient statistic.** We bin and average; we do not
   model who is influential. A weighted variant is left for the full round.
2. **Independence of posts.** No author-level random effect; the synthetic
   generator is the only place where the true dependence structure is known.
3. **English-only templates, synthetic events.** The shipped corpus is
   synthetic (see `docs/DATA_FORMAT.md` §6). Real-data adapters exist and are
   schema-validated but are *not* exercised in this round because no
   redistributable real corpus is bundled.
4. **`available_at` is exogenous.** In the synthetic corpus it is sampled with
   a lag distribution; in a real deployment it would come from the ingest log.
