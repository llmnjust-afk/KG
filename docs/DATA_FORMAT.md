# Data format

Five JSONL files, one record per line, UTF-8, ISO-8601 UTC timestamps.

```
<data_dir>/
  entities.jsonl
  events.jsonl
  observations.jsonl
  queries.jsonl
  gold.jsonl
  manifest.json        # written by save_corpus; counts + protocol tag
  config.yaml          # written by `kgor generate`; the exact config used
  generator_meta.json  # synthetic only: latent impacts, planted reversals
```

The committed sample is `data/example/` (~250 KB). The full 48-query corpus is
regenerated with:

```bash
kgor generate --config configs/default.yaml --out data/synthetic
```

---

## 1. `entities.jsonl`

| Field | Type | Required | Notes |
|---|---|---|---|
| `entity_id` | str | yes | unique across the corpus |
| `name` | str | yes | display name |
| `entity_type` | str | no | `public` / `organisation` / `creator` / `topic` / `regulator` … |
| `aliases` | list[str] | no | unused by the current methods |

Opinion subjects are `public`-ish entities; opinion objects are `topic`-ish.
The distinction is *not* enforced by the validator (a real corpus may not label it),
but `docs/TASK_DEFINITION.md` §2 defines the semantics and `tests` assume it.

## 2. `events.jsonl`

| Field | Type | Required | Notes |
|---|---|---|---|
| `event_id` | str | yes | unique |
| `event_time` | ISO-8601 | yes | when it happened |
| `published_at` | ISO-8601 | no (defaults to `available_at`) | when the source published it |
| `available_at` | ISO-8601 | yes | when the system could first see it |
| `event_type` | str | no | free-form; used only in templates |
| `text` | str | yes | what the lexical/dense baselines read |
| `keywords` | list[str] | no | unused by scoring |
| `actor_ids` | list[str] | no | must exist in `entities.jsonl` |
| `object_ids` | list[str] | no | must exist in `entities.jsonl` |

## 3. `observations.jsonl`

| Field | Type | Required | Notes |
|---|---|---|---|
| `obs_id` | str | yes | unique |
| `author_id` | str | yes | the individual posting |
| `subject_id` | str | no (defaults to `author_id`) | the **aggregate** the post counts toward |
| `object_id` | str | yes | what the post is about |
| `stance` | int | yes | one of `-1, 0, +1` |
| `published_at` | ISO-8601 | yes | |
| `available_at` | ISO-8601 | no (defaults to `published_at`) | |
| `event_refs` | list[str] | no | `event_id`s the post cites; drives the graph's `REFERENCES` edge |

`subject_id ≠ author_id` is what lets many authors roll up into one opinion subject.
If your corpus has no such grouping, omit the field and each author becomes their
own subject.

## 4. `queries.jsonl`

| Field | Type | Required | Notes |
|---|---|---|---|
| `query_id` | str | yes | unique |
| `subject_id` | str | yes | |
| `object_id` | str | yes | |
| `window_start` | ISO-8601 | yes | inclusive |
| `window_end` | ISO-8601 | yes | inclusive; `> window_start` |
| `analysis_time` | ISO-8601 | yes | `>= window_end`; the hard cutoff |
| `text` | str | no | free-text query; built from names if empty |

## 5. `gold.jsonl`

| Field | Type | Required | Notes |
|---|---|---|---|
| `query_id` | str | yes | must match a query |
| `reversal_label` | str | yes | `none` \| `neg_to_pos` \| `pos_to_neg` |
| `reversal_time` | ISO-8601 \| null | yes | required unless label is `none` |
| `evidence_event_ids` | list[str] | yes | **relevance** references, may be empty |

---

## 6. Invariants the validator enforces

`Corpus.validate()` raises on any of:

* duplicate ids within a file;
* `event_time > available_at` or `published_at > available_at`;
* `stance ∉ {-1, 0, 1}`;
* a dangling `actor_id` / `object_id` / `subject_id` / `event_ref`;
* `analysis_time < window_end`, or an empty window;
* a query with no gold row, or a gold row with no query;
* `reversal_label == "none"` carrying a `reversal_time`, or a non-`none` label
  without one;
* a gold evidence id that is not an event in the corpus.

Additional runtime invariants (checked by `kgor audit`, not by `validate`):

* every candidate event satisfies both the event-time bound and
  `available_at <= analysis_time`;
* bounded graph traversal never crosses an edge whose availability is later than
  the query's `analysis_time` (verified by an independent re-implementation);
* the temporal split never places a training query's `analysis_time` after a test
  query's.

---

## 7. Plugging in a real corpus

Write a small adapter that emits the five files above; nothing else in the pipeline
changes. The mapping is mechanical:

| Real-world field | Target |
|---|---|
| platform / group id | `Observation.subject_id` |
| issue / hashtag / claim | `Observation.object_id` (+ an `Entity` of type `topic`) |
| post text sentiment label | `Observation.stance` (−1/0/+1) |
| post timestamp | `Observation.published_at` |
| crawl timestamp | `Observation.available_at` |
| news / event timestamp | `Event.event_time` |
| article timestamp | `Event.published_at` |
| ingest timestamp | `Event.available_at` |

Points that decide whether the result is meaningful:

1. **`available_at` must be the ingest time, not a backfilled date.** If the corpus
   only has publication dates, set `available_at = published_at` and say so — the
   cutoff then degrades to a publication-time cutoff, which is weaker but honest.
2. **Stance must be per post, not per topic.** A single aggregate number per topic
   cannot produce a changepoint series.
3. **Query windows should not be centred on known events.** Drawing windows around
   known flashpoints inflates localisation scores; sample windows independently of
   the event timeline, or report the inflation explicitly.
4. **Evidence labels are the expensive part.** Without them `evidence_*` metrics are
   `NaN` and only the reversal head is evaluable. The cheapest defensible protocol is
   200–300 double-annotated queries with Cohen's κ reported.

### Status

The adapter path is **defined but not exercised**. No real corpus is bundled, so
`kgor` has never been run on real data. Any table produced by this repository is a
synthetic-corpus table.

---

## 8. What the synthetic generator plants (`data/synth.py`)

| Parameter (`synthesis.*`) | Default | Effect |
|---|---|---|
| `n_objects` | 48 | topics; one query per topic |
| `n_subjects` | 3 | aggregates observations roll up into |
| `n_actors_per_object` | 30 | distinct post authors per topic |
| `n_events_per_object` | 20 | background events per topic |
| `n_days` | 180 | corpus span |
| `posts_per_actor_per_week` | 2.0 | post rate → ~74k observations |
| `noise` | 0.35 | Gaussian noise on the latent stance |
| `reversal_prob` | 0.75 | chance a topic gets a planted trigger event |
| `trigger_impact` | 1.1 | signed latent effect of the trigger |
| `ingest_lag_mean_days` / `_max_days` | 1.0 / 6.0 | sampled `available_at − published_at` |
| `lexical_confounder` | true | on-topic but inert event placed near the trigger |
| `temporal_confounder` | true | high-impact event placed *before* the window |
| `gold_from` | `planted` | label source: `planted` latent state or `detector` |

Latent dynamics: each topic has a base stance; every event adds
`impact · exp(−Δt / 20 d)` from its time onward; posts sample the rounded latent
value with 8 % label noise. A trigger flips the sign of `impact` and is the only
source of a *materialised* reversal; the gold label is `none` if the realised
pre/post gap around the trigger is below `changepoint.min_delta`.

Reference evidence is *not* "the trigger". It is every event whose latent influence
at the reversal moment exceeds 0.25, capped at 3, restricted to the candidate scope.
That is what makes the ranking target non-trivial and what the `graph` and `shift`
components are trying to recover.

### 7.1 Implemented adapter: Wikipedia Articles for Deletion

The first real adapter is shipped and was run (`kgor import-afd`,
`src/kgor/data/afd.py`). Source: ConvoKit `wiki-articles-for-deletion-corpus`,
CC BY-SA 4.0 (Wikipedia revision history), unpacked to a local directory.

| kgor field | source | assumption |
|---|---|---|
| object | `afd:<conversation_id>` | the deletion discussion is the object of the community's stance |
| subject | `community` (single entity) | the stance series is an aggregate over voters, not one person |
| event | every utterance (nomination, vote, comment), text capped at 2,000 chars | revisions are visible immediately, so `available_at = published_at = timestamp` |
| `event.citations` | `meta.citations` filtered to ids inside the conversation | citation targets outside the thread (policy pages) are dropped |
| observation | one per vote: `delete = +1`, `keep = -1`, `other`/missing = `0` | votes are the only explicit stance signal; comments are events, not observations |
| gold label | rule: sign of the vote balance in the first 30 % vs the last 30 % | **not** human annotation |
| gold time | first vote after which the remaining balance keeps the final sign | **not** human annotation; independent of the BIC detector |
| gold evidence | none | the corpus does not say *which* argument convinced *which* voter |

Because `gold.evidence_event_ids` is empty everywhere, `evidence_metrics` returns
`NaN` and attribution is simply **not evaluated** on this corpus — it is not scored
as zero. `gold_visibility_report` reports `visible_fraction: null` for the same
reason.

Filters: `--min-votes 10` (fewer cannot support a 4-observation bin), span ≤ 365
days (a handful of discussions contain a timestamp from a mis-signed comment,
spans up to 48 years), and a capped number of no-flip discussions
(`keep_negatives`, default 150) so that abstention is scored instead of being free.

Known gap this exposed: the graph builder previously had no citation edges, so a
single-discussion corpus collapsed the graph term (every event shares one object).
`Event.citations` and the `CITES` edge type were added for this adapter
(`GRAPH_VERSION = 4`).
