# Evidence ordering in Wikipedia deletion discussions

A discussion can contain evidence from both sides of a change in stance while
its first five retrieved items show only one side. The AfD experiments ask how
often ordering alone changes that outcome for a reader.

## Run the example

From the repository root, use Python 3.10 or later. The example uses invented
signals and judgments and needs only the standard library.

```bash
python3 scripts/afd_acl_display.py
```

The same eight items appear in all three orders. Explicit votes take priority.
Within each priority group, `original` keeps the retrieval order, `pair` moves
the earliest and latest items to the front, and `alternate` continues taking
items from opposite ends of the timeline. Judgments enter only at evaluation.

| Order | First rank with both phases | Both@5 | Two@5 |
|---|---:|---:|---:|
| Original | 6 | 0 | 0 |
| Pair | 2 | 1 | 0 |
| Alternate | 2 | 1 | 1 |

**Both@5** requires direct evidence (grade 2) for each phase in the first five
items. **Two@5** additionally requires two distinct identified speakers on
each side, with before evidence at or before the left boundary and after
evidence at or after the right boundary. The demonstration also distinguishes
three reasons for failure. The entire list can lack qualifying speakers, vote
priority can rule out a successful subset, or the order can miss a feasible
subset. These example values are synthetic.

## Which fifth item helps?

The retrospective controls run offline with the same Python version.

~~~bash
python3 scripts/afd_acl_posthoc.py
python3 -m unittest discover -s tests -p 'test_afd_acl_posthoc.py'
~~~

In two invented eight-item lists, the first four results are items 1, 8, 2
and 7 in time order numbering. Resuming retrieval order adds item 6.
Continuing to alternate adds item 3. The examples differ in which phase
needs a second eligible speaker.

| Missing side | Resume after two pairs | Continue alternating |
|---|---:|---:|
| Earlier | 0 | 1 |
| Later | 1 | 0 |

The script keeps ranking inputs separate from scoring inputs.

* `controls(order, signals, labels)` accepts a vote-first order of up to ten
  distinct indices, the signals used by the original example and one parsed
  label per item (`keep`, `delete` or `None`). It returns the original two
  prefixes, the two-pair control, two vote-constrained prefixes and all
  permissible choices at position five. In a new priority group the
  two-pair rule starts again with that group's earliest contribution.
* `quota` keeps the first two positions and the count of explicit votes in
  the prefix. It chooses the earliest rank tuple that gives at least two
  votes for each side. When no tuple qualifies, the original prefix stays.
  Only this control reads which outcome an explicit vote favors.
* `assess` uses the same judgments, boundaries and eligibility rules for
  all orders. It checks every legal fifth item to determine whether the
  choice can change success. This is a diagnostic using labels after scoring.
* `intersection` requires two aligned judgment lists. An item counts only
  when both assessors grade it as direct evidence for the same phase.
  This is stricter than agreement that an entire list succeeds.

These analyses leave the prespecified sampling, ranking and scoring workflow
unchanged. The examples have no source text, user handles or human judgments.

## Run the tests

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
```

For just the new-study workflow, run
`python -m unittest discover -s tests -p 'test_afd_acl_generalization.py'`.
It uses temporary files and synthetic discussions to check sampling, repeated
IDs, packet integrity, adjudication, ranking and paired scoring.

## Code map

| Task | Entry points | Scope |
|---|---|---|
| Detect a sustained change | [Vote scans](../src/kgor/afd_detection.py), [temporal variants](../src/kgor/afd_time_v3.py) | Vote sequences, time estimates and abstentions |
| Compare retrieval methods | [Fallback runner](../scripts/run_afd_fallback_holdout.py), [controls](../scripts/run_afd_acl_controls.py) | Fixed pools, BM25 fallback and optional neural rankings |
| Assess reviewer sensitivity | [Agreement](../scripts/afd_cross_agreement.py), [sensitivity](../scripts/eval_afd_review_sensitivity.py) | Compare human judgments separately from later revisions |
| Evaluate a new holdout | [Holdout runner](../scripts/run_afd_acl_holdout.py), [protocol](AFD-ACL-HOLDOUT-V1.md) | Compare Both@5 on disjoint discussions |
| Test a fixed ordering rule | [Generalization runner](../scripts/run_afd_acl_generalization.py), [protocol](AFD-ACL-GENERALIZATION-V1.md) | Compare alternate and pair on Two@5 using the same retrieved items |
| Audit paired totals | [Aggregate verifier](../scripts/verify_afd_counts.py) | Check study sizes, paired differences, exact McNemar probabilities, strata and speaker grids |
| Examine alternative prefixes | [Fixed-list controls](../scripts/afd_acl_posthoc.py) | Check the fifth position, vote balance and item agreement |
| Verify additional tables | [Diagnostic verifier](../scripts/verify_afd_diagnostics.py) | Cross-check paired margins, subgroups and bootstrap frequencies |

The [ordering implementation](../scripts/afd_acl_display.py) is shared by the
example and the generalization runner. See the [synthetic integration test](../tests/test_afd_acl_generalization.py)
for a small worked example of the complete review workflow.

## Historical runs and required inputs

The study runners implement `check`, `prepare`, `verify`, `adjudicate`,
`freeze`, `rank` and `score`. The first step checks existing inputs. Preparing
a study requires the source corpus, historical exclusions and configuration.
Freezing requires completed discussion review and adjudication. Scoring
requires completed evidence judgments. Optional neural comparisons use the
[model manifest](../configs/afd_neural_models_v1.json) and a separately
verified Python environment. Set `AFD_BASE_PYTHON` to that interpreter when
using `scripts/setup_afd_neural.sh`.

The public tree omits original discussion archives, individual returns,
manuscripts, model weights and private run directories. Several audit and
manuscript scripts refer to those local files. Some protocol links point into
the original research archive. The published examples use placeholder reviewer
IDs and portable paths. The historical SHA-256 values remain unchanged, so
replaying a locked run requires the exact archived code, documents and
inputs. Keep frozen workspaces separate from this checkout.

To validate an existing version 9 aggregate export, put `paired_counts.csv`
and `speaker_counts.csv` together and run
`python3 scripts/verify_afd_counts.py /path/to/export`. This checks arithmetic
and consistency within the tables. It cannot recover individual judgments or
establish that reviewers worked independently.

### Additional checks for an aggregate export

For a complete export, run the original count check and the diagnostic check
on the same directory. Both use the Python standard library.

~~~bash
python3 scripts/verify_afd_counts.py /path/to/export
python3 scripts/verify_afd_diagnostics.py /path/to/export
~~~

The first program takes `paired_counts.csv` and `speaker_counts.csv`.
The second uses `paired_counts.csv` and the following additional tables.

| File | What it checks |
|---|---|
| `diagnostics.csv` | Counts when returning to retrieval order after two pairs |
| `fifth.csv` | Five mutually exclusive cases and their success, gain and loss totals |
| `opening.csv` | Paired counts grouped by the first two results |
| `agreement.csv` | Original, common-list and common-item margins |
| `sensitivity.csv` | Separate original, endpoint-masked and revised comparisons |
| `bootstrap_counts.csv` | Frequencies of signed net gains from the planned resamples |

The last table permits a percentile check without individual resampling
records. The public examples and tests use invented data. Real review tables,
private exports and unpublished manuscripts remain outside this repository.
