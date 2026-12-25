"""Exercise neural-run transactions with explicitly synthetic model outputs.

These fixtures test data preservation and pool handling, not neural accuracy.
No pretrained weights or purported human judgments are created by this test.
"""

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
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
import eval_afd_graph_mechanism as mechanism_runner
import eval_afd_neural as runner
import score_afd_graph_mechanism as mechanism_scorer
import score_afd_neural_pool as scorer
from afd_neural_models import MODEL_REPOSITORIES
from kgor.methods.base import ScoredEvent


SPEC = importlib.util.spec_from_file_location(
    "neural_source_fixture", Path(__file__).with_name("test_afd_graph_mechanism_integration.py"))
source_fixture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source_fixture)


class SyntheticRanker:
    """Deliberately artificial rankings used only inside this test transaction."""

    instances = []

    def __init__(self, lock, cache_dir, device="cpu", batch_size=8, threads=1, local_files_only=False):
        self.metadata = {"models": deepcopy(lock.get("models", lock)), "runtime": {
            "device": device, "synthetic_fixture": True, "training": False,
            "batch_size": batch_size, "threads": threads,
        }}
        self.diagnostics = []
        self.calls = []
        self.closed = False
        self.instances.append(self)

    def score(self, model_key, query, events):
        self.calls.append((model_key, query, tuple(event.event_id for event in events)))
        # Both synthetic models score all candidates, including those outside
        # the old ten-method pool, without using labels or detector anchors.
        direction = -1 if model_key == "e5_base_v2" else 1
        values = [ScoredEvent(event.event_id, float(direction * int(event.event_id))) for event in events]
        values.sort(key=lambda item: (-item.score, item.event_id))
        self.diagnostics.append({
            "model_key": model_key, "candidate_count": len(events),
            "candidate_event_ids": [event.event_id for event in events],
            "max_length": 512, "candidate_truncated": 0, "query_truncated": False,
            "query_tokens_untruncated": 4, "candidate_tokens_untruncated": [8] * len(events),
            "pair_tokens_untruncated": [12] * len(events), "input_tokens_used": 12 * len(events),
            "inference_seconds": 0.0, "synthetic_fixture": True,
        })
        return values

    def close(self):
        self.closed = True


def confirm_synthetic_rows(path):
    rows = formal.read_csv(path)
    for row in rows:
        if row["human_confirmation_status"] != "confirmed":
            row.update(relevance_0_1_2="1", phase="context",
                       review_note="Synthetic test label; not an actual human judgment.",
                       reviewer_id="fixture_reviewer", reviewed_at="2020-02-01",
                       human_confirmation_status="confirmed")
    formal.write_csv(path, formal.REVIEW_FIELDS, rows)
    return rows


def mechanism_fixture(root):
    original, prior, original_source = source_fixture.fixture(root)
    output = root / "mechanism"
    with patch.object(mechanism_runner, "prepare_inputs", return_value=original_source), redirect_stdout(io.StringIO()):
        mechanism_runner.run(original, prior, root / "labels", root / "raw", output)
    confirmed = output / "review/review_pool_judged.csv"
    confirm_synthetic_rows(confirmed)
    mechanism_scorer.write_scores(output, confirmed)
    content = (output / "manifest.json").read_bytes()
    manifest = json.loads(content)
    payload = {name: (output / name).read_bytes() for name in manifest["output_sha256"]}
    prior_content = confirmed.read_bytes()
    judgments = scorer.formal.checked_judgments(payload["review/review_pool.csv"], prior_content)
    source = {
        "loaded": original_source["loaded"], "manifest": manifest, "manifest_content": content,
        "payload": payload, "prior_content": prior_content,
        "source_settings": {
            setting: scorer.formal.checked_setting(
                payload[f"{setting}/candidates.csv"], payload[f"{setting}/rankings.csv"],
                payload[f"{setting}/review_pool.csv"], judgments, mechanism_scorer.METHODS,
                set(manifest["ranking_discussion_ids"])) for setting in scorer.SETTINGS
        },
    }
    return output, confirmed, source


class NeuralIntegrationTests(unittest.TestCase):
    def test_alias_transaction_preserves_ten_arms_and_all_cases_until_expanded_pool_confirmation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir, prior_path, source = mechanism_fixture(root)
            output = root / "neural_results"
            model_lock = root / "synthetic_models.lock.json"
            model_lock.write_text(json.dumps({"models": {
                name: {"repo_id": repo, "revision": "a" * 40, "max_length": 512}
                for name, repo in MODEL_REPOSITORIES.items()
            }}))
            alias = root / "repository_alias"
            alias.symlink_to(runner.ROOT, target_is_directory=True)
            aliased_entrypoint = alias / "scripts/eval_afd_neural.py"
            self.assertEqual(aliased_entrypoint.resolve(), Path(runner.__file__).resolve())
            with self.assertRaises(ValueError):
                aliased_entrypoint.relative_to(runner.ROOT)
            before = {str(path.relative_to(source_dir)): path.read_bytes()
                      for path in source_dir.rglob("*") if path.is_file()}
            SyntheticRanker.instances.clear()
            with (patch.object(runner, "prepare_inputs", return_value=source),
                  patch.object(runner, "prepare_models", return_value={}) as prepare_models,
                  patch.object(runner, "NeuralRanker", SyntheticRanker),
                  patch.object(runner, "__file__", str(aliased_entrypoint)),
                  redirect_stdout(io.StringIO())):
                runner.run(source_dir, prior_path, root / "labels", root / "raw", output,
                           model_lock=model_lock, model_cache=root / "model_cache", device="cpu",
                           batch_size=8, threads=1, local_files_only=True, score_if_complete=True)
            prepare_models.assert_called_once_with(
                json.loads(model_lock.read_text()), root / "model_cache", local_files_only=True)
            self.assertEqual(len(SyntheticRanker.instances), 1)
            ranker = SyntheticRanker.instances[0]
            self.assertEqual(len(ranker.calls), 122 * 2 * 2)
            self.assertTrue(ranker.closed)
            snapshot = output / "code/scripts/eval_afd_neural.py"
            self.assertEqual(snapshot.read_bytes(), Path(runner.__file__).read_bytes())
            self.assertFalse((output / "pooled_eval").exists(), "Unknown judgments must not be scored as zero")
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(tuple(manifest["methods"]), scorer.METHODS)
            self.assertEqual(manifest["ranking_discussion_ids"], source["manifest"]["ranking_discussion_ids"])
            self.assertGreater(manifest["judgment_reuse"]["pending"], 0)
            self.assertEqual(manifest["settings_summary"]["predicted_time"]["tergra_bm25_fallback_discussions"], 92)
            for relative, expected in manifest["output_sha256"].items():
                self.assertEqual(scorer.digest((output / relative).read_bytes()), expected)
            self.assertNotIn("review/review_pool_judged.csv", manifest["output_sha256"])
            self.assertEqual((output / "inputs/source_manifest.json").read_bytes(), source["manifest_content"])
            for setting in scorer.SETTINGS:
                rows = formal.read_csv(output / setting / "rankings.csv")
                _, old_rows = scorer.read_csv(source["payload"][f"{setting}/rankings.csv"])
                self.assertEqual([row for row in rows if row["method"] in mechanism_scorer.METHODS], old_rows)
                self.assertEqual(len(rows), 122 * 12 * 10)
                for kind in ("candidates", "cohort"):
                    self.assertEqual((output / setting / f"{kind}.csv").read_bytes(), source["payload"][f"{setting}/{kind}.csv"])
                self.assertEqual((output / "inputs" / f"{setting}_source_rankings.csv").read_bytes(),
                                 source["payload"][f"{setting}/rankings.csv"])
                neural_rows = [row for row in rows if row["method"] in scorer.NEURAL_METHODS]
                self.assertEqual({row["ranking_mode"] for row in neural_rows}, {"independent_baseline"})
                for method in scorer.NEURAL_METHODS:
                    self.assertEqual({row["discussion_id"] for row in neural_rows if row["method"] == method},
                                     set(manifest["ranking_discussion_ids"]))
            predicted = formal.read_csv(output / "predicted_time/rankings.csv")
            bm25 = [row["event_id"] for row in predicted if row["discussion_id"] == "1030" and row["method"] == "bm25"]
            for method in scorer.NEURAL_METHODS:
                neural = [row["event_id"] for row in predicted if row["discussion_id"] == "1030" and row["method"] == method]
                self.assertNotEqual(neural, bm25, "Synthetic neural order must not inherit frozen fallback")
            judged_path = output / "review/review_pool_judged.csv"
            judged = formal.read_csv(judged_path)
            prior = scorer.formal.index_rows(formal.read_csv(prior_path))
            pending = []
            for row in judged:
                key = row["discussion_id"], row["event_id"]
                if key in prior:
                    self.assertEqual(row, prior[key])
                else:
                    self.assertEqual(row["human_confirmation_status"], "pending")
                    self.assertEqual(row["relevance_0_1_2"], "")
                    pending.append(row)
            self.assertEqual(len(pending), manifest["judgment_reuse"]["pending"])
            with self.assertRaisesRegex(ValueError, "missing or invalid relevance"):
                scorer.write_scores(output, judged_path)
            self.assertFalse((output / "pooled_eval").exists())
            confirmed = confirm_synthetic_rows(judged_path)
            report = scorer.write_scores(output, judged_path)
            self.assertEqual(report["shared_graded_events"], len(confirmed))
            self.assertTrue((output / "pooled_eval/summary.md").is_file())
            for setting in scorer.SETTINGS:
                result = report["settings"][setting]
                self.assertEqual(result["discussions"], 122)
                self.assertEqual(result["scores"]["tergra"], result["scores"]["tergra_flat_equivalent"])
                for method in scorer.NEURAL_METHODS:
                    self.assertEqual(result["ranking_modes"][method], {"independent_baseline": 122})
            with patch.object(runner, "prepare_inputs", side_effect=AssertionError("must refuse before reading inputs")):
                with self.assertRaisesRegex(ValueError, "new directory"):
                    runner.run(source_dir, prior_path, root / "labels", root / "raw", output,
                               model_lock=model_lock, model_cache=root / "model_cache")
            self.assertEqual({str(path.relative_to(source_dir)): path.read_bytes()
                              for path in source_dir.rglob("*") if path.is_file()}, before)


if __name__ == "__main__":
    unittest.main()
