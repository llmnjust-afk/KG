"""Exercise the real mechanism runner transaction on 122 synthetic discussions."""

import csv
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_formal as formal
import eval_afd_graph_mechanism as runner
import score_afd_graph_mechanism as scorer
from kgor.config import Config
from kgor.graph.builder import build_graph
from kgor.schema import format_time, parse_time


def csv_bytes(fields, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def fixture(root):
    """Frozen source rankings are synthetic inputs, not benchmark measurements.

    All six source arms deliberately share a legal order. A remote same-author
    neighbor enters the old top ten; removing its bonus retrieves event 12,
    which is absent from the original cross-setting judgment pool.
    """
    cfg = Config.from_dict({"data": {"lookback_days": 0}, "method": {"top_k": 10}})
    start = parse_time("2020-01-01T00:00:00Z").timestamp()
    reference = parse_time(start + 6.5 * 86400)
    template = [dict(id=str(i), conversation_id="1000", timestamp=start + i * 86400,
                     speaker="same_author" if i in {9, 13} else str(i),
                     text="The source supports a discussion.",
                     meta={"type": "vote" if i == 9 else "non-voting comment",
                           "label": "keep" if i == 9 else ""}) for i in range(16)]
    orders = {}
    for setting in runner.SETTINGS:
        corpus, query = formal.build_corpus("1000", "Title", template,
                                            {"6", "7"} if setting == "given_interval" else set())
        orders[setting] = formal.AnchoredTERGRA(cfg, build_graph(corpus), reference).predict(corpus, query).attribution
    ids = [str(1000 + i) for i in range(122)]
    packet = root / "packet"
    packet.mkdir()
    (packet / "discussions.md").write_text("\n".join(f"## 讨论 {did}\n\nSynthetic source material.\n" for did in ids))
    loaded = {"cfg": cfg, "packet": packet,
              "sampling": {"selected": [{"discussion_id": did, "article_title": "Title", "stratum": "synthetic"} for did in ids]},
              "labels": {did: {"direction": "delete_to_keep", "interval_start_event_id": "6",
                               "interval_end_event_id": "7", "note": "Synthetic fixture target."} for did in ids},
              "raw": {}, "events": {}}
    for did in ids:
        rows = deepcopy(template)
        for row in rows:
            row["conversation_id"] = did
            loaded["events"][did, row["id"]] = row
        loaded["raw"][did] = rows
    source_dir = root / "source"
    source_dir.mkdir()
    payload = {"effective_config.json": json.dumps(cfg.to_dict()).encode()}
    shared = set()
    for setting in runner.SETTINGS:
        candidate_rows, ranks, cohorts, pool = [], [], [], set()
        for index, did in enumerate(ids):
            fallback = setting == "predicted_time" and index >= 30
            masked = {"6", "7"} if setting == "given_interval" else set()
            candidates = [row for row in loaded["raw"][did] if row["id"] not in masked]
            candidate_rows.extend({"discussion_id": did, "event_id": row["id"],
                                   "event_time_utc": format_time(parse_time(row["timestamp"]))} for row in candidates)
            cohorts.append({"discussion_id": did, "stratum": "synthetic", "direction": "delete_to_keep",
                            "candidate_count": len(candidates), "reference_time": "" if fallback else format_time(reference),
                            "tergra_bm25_fallback": str(fallback), "masked_endpoint_ids": ";".join(sorted(masked))})
            for method in formal.METHODS:
                mode = "independent_baseline" if method in {"bm25", "lsa_dense"} else "bm25_fallback" if fallback else setting
                for rank, item in enumerate(orders[setting], 1):
                    ranks.append({"discussion_id": did, "method": method, "event_id": item.event_id,
                                  "rank": rank, "score": item.score, "ranking_mode": mode})
                    pool.add((did, item.event_id))
        payload[f"{setting}/candidates.csv"] = csv_bytes(list(candidate_rows[0]), candidate_rows)
        payload[f"{setting}/rankings.csv"] = csv_bytes(list(ranks[0]), ranks)
        payload[f"{setting}/cohort.csv"] = csv_bytes(list(cohorts[0]), cohorts)
        payload[f"{setting}/review_pool.csv"] = csv_bytes(["discussion_id", "event_id"],
            [{"discussion_id": did, "event_id": eid} for did, eid in sorted(pool)])
        shared |= pool
    formal.create_review(source_dir, shared, loaded)
    prior_pool = (source_dir / "review/review_pool.csv").read_bytes()
    payload["review/review_pool.csv"] = prior_pool
    prior_rows = formal.read_csv(source_dir / "review/review_pool.csv")
    for row in prior_rows:
        row.update(relevance_0_1_2="2", phase="before" if int(row["event_id"]) < 7 else "after",
                   review_note="Synthetic fixture judgment; not a real human label.", reviewer_id="fixture_reviewer",
                   reviewed_at="2020-02-01", human_confirmation_status="confirmed")
    prior_content = csv_bytes(formal.REVIEW_FIELDS, prior_rows)
    prior_path = source_dir / "review/review_pool_judged_confirmed.csv"
    prior_path.write_bytes(prior_content)
    for rel, content in payload.items():
        path = source_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {"artifact_type": "afd_formal_run_v1", "methods": list(formal.METHODS),
                "settings": list(runner.SETTINGS), "seed": 13, "ranking_discussion_ids": ids,
                "strata": dict.fromkeys(ids, "synthetic"), "directions": dict.fromkeys(ids, "delete_to_keep"),
                "frozen_labels_manifest_sha256": "synthetic-label-fixture",
                "output_sha256": {rel: hashlib.sha256(content).hexdigest() for rel, content in payload.items()}}
    manifest_content = json.dumps(manifest).encode()
    (source_dir / "manifest.json").write_bytes(manifest_content)
    return source_dir, prior_path, {"loaded": loaded, "payload": payload, "manifest": manifest,
                                    "manifest_content": manifest_content, "prior_content": prior_content}


class MechanismIntegrationTests(unittest.TestCase):
    def test_run_via_repository_alias_preserves_source_and_scores_after_confirmation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir, prior_path, source = fixture(root)
            output = root / "results"
            # Use a symlink and the canonical path to the same repository.
            # __file__ retains the invocation alias while runner.ROOT is resolved.
            alias = root / "repository_alias"
            alias.symlink_to(runner.ROOT, target_is_directory=True)
            aliased_entrypoint = alias / "scripts/eval_afd_graph_mechanism.py"
            self.assertEqual(aliased_entrypoint.resolve(), Path(runner.__file__).resolve())
            with self.assertRaises(ValueError):
                aliased_entrypoint.relative_to(runner.ROOT)
            before = {str(path.relative_to(source_dir)): path.read_bytes()
                      for path in source_dir.rglob("*") if path.is_file()}
            # Only the expensive real-corpus input loader is substituted. The
            # 122-case loop, code snapshots, pool and transaction all run; the
            # invocation alias reproduces the previously failing relative_to.
            with (patch.object(runner, "prepare_inputs", return_value=source),
                  patch.object(runner, "__file__", str(aliased_entrypoint)),
                  redirect_stdout(io.StringIO())):
                runner.run(source_dir, prior_path, root / "labels", root / "raw", output, score_if_complete=True)
            code_snapshot = output / "code/scripts/eval_afd_graph_mechanism.py"
            self.assertTrue(code_snapshot.is_file())
            self.assertEqual(code_snapshot.read_bytes(), Path(runner.__file__).read_bytes())
            self.assertFalse((output / "pooled_eval").exists(), "Incomplete grades must block automatic scoring")
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["flat_equivalence_checked_cases"], 244)
            self.assertEqual(manifest["judgment_reuse"]["pending"], 122)
            self.assertEqual(manifest["settings_summary"]["predicted_time"]["tergra_bm25_fallback_discussions"], 92)
            self.assertEqual(tuple(manifest["methods"]), runner.METHODS)
            for relative, expected in manifest["output_sha256"].items():
                self.assertEqual(hashlib.sha256((output / relative).read_bytes()).hexdigest(), expected)
            self.assertNotIn("review/review_pool_judged.csv", manifest["output_sha256"])
            for setting in runner.SETTINGS:
                rows = formal.read_csv(output / setting / "rankings.csv")
                _, old_rows = runner.scoring.read_csv(source["payload"][f"{setting}/rankings.csv"])
                self.assertEqual([row for row in rows if row["method"] in formal.METHODS], old_rows)
                self.assertEqual(len(rows), 122 * 10 * 10)
                self.assertEqual((output / setting / "cohort.csv").read_bytes(), source["payload"][f"{setting}/cohort.csv"])
            judged_path = output / "review/review_pool_judged.csv"
            judged = formal.read_csv(judged_path)
            prior = runner.scoring.index_rows(formal.read_csv(prior_path))
            pending = []
            for row in judged:
                key = row["discussion_id"], row["event_id"]
                if key in prior:
                    self.assertEqual(row, prior[key])
                else:
                    self.assertEqual(row["event_id"], "12")
                    self.assertEqual(row["human_confirmation_status"], "pending")
                    self.assertEqual(row["relevance_0_1_2"], "")
                    pending.append(row)
            self.assertEqual(len(pending), 122)
            guide = (output / "review/README.md").read_text()
            self.assertIn("scripts/score_afd_graph_mechanism.py", guide)
            self.assertNotIn("本轮所有等级均留空", guide)
            with self.assertRaisesRegex(ValueError, "missing or invalid relevance"):
                scorer.load_and_score(output, judged_path)
            for row in pending:
                row.update(relevance_0_1_2="1", phase="context", review_note="Synthetic added-candidate judgment.",
                           reviewer_id="fixture_reviewer", reviewed_at="2020-02-01", human_confirmation_status="confirmed")
            formal.write_csv(judged_path, formal.REVIEW_FIELDS, judged)
            report = scorer.write_scores(output, judged_path)
            self.assertEqual(report["shared_graded_events"], len(judged))
            self.assertTrue((output / "pooled_eval/summary.md").exists())
            for setting in runner.SETTINGS:
                scores = report["settings"][setting]["scores"]
                self.assertEqual(scores["tergra_flat_equivalent"], scores["tergra"])
                self.assertEqual(report["settings"][setting]["discussions"], 122)
            with patch.object(runner, "prepare_inputs", side_effect=AssertionError("must refuse before reading inputs")):
                with self.assertRaisesRegex(ValueError, "new directory"):
                    runner.run(source_dir, prior_path, root / "labels", root / "raw", output)
            self.assertEqual({str(path.relative_to(source_dir)): path.read_bytes()
                              for path in source_dir.rglob("*") if path.is_file()}, before)


if __name__ == "__main__":
    unittest.main()
