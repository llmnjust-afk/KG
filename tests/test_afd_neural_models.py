"""Neural inference contracts, using small fixtures without torch/weights."""

from contextlib import nullcontext
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import afd_neural_models as neural


def model_lock():
    return {key: {"repo_id": repo, "revision": str(index) * 40, "max_length": 512}
            for index, (key, repo) in enumerate(neural.MODEL_REPOSITORIES.items(), 1)}


def events(*ids):
    return [SimpleNamespace(event_id=eid, text="Source text " + eid) for eid in ids]


class CachedHub:
    """A tiny Hub cache with real snapshot-to-blob symlinks and no network."""

    common = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json"}
    required = {"e5_base_v2": common | {"vocab.txt"},
                "bge_reranker_v2_m3": common | {"sentencepiece.bpe.model"}}

    def __init__(self, cache, *, missing_bge_weights=False):
        self.snapshots = {}
        self.downloads = []
        self.calls = []
        self.cache = cache
        for key, item in model_lock().items():
            repo = cache / ("models--" + item["repo_id"].replace("/", "--"))
            snapshot = repo / "snapshots" / item["revision"]
            snapshot.mkdir(parents=True)
            (repo / "blobs").mkdir()
            self.snapshots[item["repo_id"]] = snapshot
            for name in self.required[key]:
                if missing_bge_weights and key == "bge_reranker_v2_m3" and name == "model.safetensors":
                    continue
                self.store(snapshot, name)
            (snapshot / "pytorch_model.bin").write_bytes(b"ignored")

    @staticmethod
    def store(snapshot, name):
        blob = snapshot.parents[1] / "blobs" / hashlib.sha256(name.encode()).hexdigest()
        blob.write_bytes(name.encode())
        (snapshot / name).symlink_to(blob)

    def hf_hub_download(self, repo_id, filename, *, revision, cache_dir, local_files_only, resume_download, **kwargs):
        snapshot = self.snapshots[repo_id]
        self.calls.append((repo_id, filename, revision, Path(cache_dir), local_files_only, resume_download))
        path = snapshot / filename
        if not path.is_file():
            if local_files_only:
                raise FileNotFoundError(filename)
            self.downloads.append((repo_id, filename))
            self.store(snapshot, filename)
        return str(path)


class Tensor:
    """Tiny numpy-backed tensor fixture for masking and batched inference."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, item):
        return Tensor(self.value[item])

    def __invert__(self):
        return Tensor(~self.value)

    def __truediv__(self, other):
        return Tensor(self.value / other.value)

    def bool(self):
        return Tensor(self.value.astype(bool))

    def masked_fill(self, mask, fill):
        return Tensor(np.where(mask.value, fill, self.value))

    def sum(self, dim=None):
        return Tensor(self.value.sum(axis=dim))

    def clamp(self, min):
        return Tensor(np.maximum(self.value, min))

    def reshape(self, *shape):
        return Tensor(self.value.reshape(*shape))

    def float(self):
        return Tensor(self.value.astype(np.float32))

    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def item(self):
        return self.value.item()


class Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return {"input_ids": Tensor([[len(text), 2, 0] for text in texts]),
                "attention_mask": Tensor([[1, 1, 0] for _ in texts])}


class NeuralContractsTest(unittest.TestCase):
    def ranker(self, **kwargs):
        return neural.NeuralRanker(model_lock(), Path("/tmp/unused-model-cache"), **kwargs)

    def test_lock_requires_named_repositories_exact_commits_and_length(self):
        valid = model_lock()
        self.assertEqual(neural.checked_lock({"models": valid}), valid)
        for field, value in [("revision", "main"), ("revision", "a" * 39),
                             ("repo_id", "untrusted/model"), ("max_length", 1024)]:
            invalid = deepcopy(valid)
            invalid["e5_base_v2"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                neural.checked_lock(invalid)
        with self.assertRaises(ValueError):
            neural.checked_lock({"e5_base_v2": valid["e5_base_v2"]})

    def test_constructor_is_lazy_and_validates_options(self):
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "huggingface_hub": None}):
            ranker = self.ranker()
            self.assertIsNone(ranker._model)
            self.assertTrue(ranker.metadata["runtime"]["python_version"])
            self.assertTrue(ranker.metadata["runtime"]["platform"])
            ranker.close()
        for kwargs in ({"device": "tpu"}, {"batch_size": 0}, {"threads": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.ranker(**kwargs)

    def test_prepare_downloads_only_pinned_weights_and_tokenizers_and_hashes(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            hub = CachedHub(cache)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                metadata = neural.prepare_models(model_lock(), cache, local_files_only=True)
            self.assertEqual(hub.downloads, [])
            self.assertCountEqual(hub.calls, [
                (item["repo_id"], filename, item["revision"], cache.resolve(), True, True)
                for key, item in model_lock().items() for filename in hub.required[key]])
            for key, item in metadata.items():
                self.assertEqual(item["revision"], model_lock()[key]["revision"])
                self.assertEqual(Path(item["snapshot_path"]), hub.snapshots[item["repo_id"]].resolve())
                self.assertEqual(set(item["files_sha256"]), hub.required[key])
                self.assertEqual(item["files_sha256"]["model.safetensors"],
                                 hashlib.sha256(b"model.safetensors").hexdigest())
                self.assertFalse(item["trust_remote_code"])

    def test_prepare_fills_only_missing_bge_weights_in_partial_snapshot(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            hub = CachedHub(cache, missing_bge_weights=True)
            lock = model_lock()
            key = "bge_reranker_v2_m3"
            item = lock[key]
            item["weights_sha256"] = hashlib.sha256(b"model.safetensors").hexdigest()
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                prepared = neural.prepare_models(lock, cache)
            self.assertEqual(hub.downloads, [(item["repo_id"], "model.safetensors")])
            self.assertIn((item["repo_id"], "model.safetensors", item["revision"], cache.resolve(),
                           False, True), hub.calls)
            self.assertEqual(prepared[key]["files_sha256"]["model.safetensors"], item["weights_sha256"])

    def test_offline_partial_snapshot_names_missing_weights_and_never_downloads(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            hub = CachedHub(cache, missing_bge_weights=True)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), self.assertRaises(RuntimeError) as caught:
                neural.prepare_models(model_lock(), cache, local_files_only=True)
            self.assertIn("bge_reranker_v2_m3", str(caught.exception))
            self.assertIn("model.safetensors", str(caught.exception))
            self.assertEqual(hub.downloads, [])
            self.assertTrue(all(call[4] for call in hub.calls))

    def test_prepare_rejects_empty_weights_or_wrong_weight_digest(self):
        for actual in (b"", b"corrupted weights"):
            with self.subTest(actual=actual), TemporaryDirectory() as tmp:
                cache = Path(tmp)
                hub = CachedHub(cache)
                lock = model_lock()
                item = lock["bge_reranker_v2_m3"]
                if actual:
                    item["weights_sha256"] = hashlib.sha256(b"model.safetensors").hexdigest()
                (hub.snapshots[item["repo_id"]] / "model.safetensors").write_bytes(actual)
                with patch.dict(sys.modules, {"huggingface_hub": hub}), self.assertRaises(ValueError):
                    neural.prepare_models(lock, cache, local_files_only=True)

    def test_prepare_rejects_different_snapshot_revision(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            hub = CachedHub(cache)
            item = model_lock()["e5_base_v2"]
            snapshot = hub.snapshots[item["repo_id"]]
            hub.snapshots[item["repo_id"]] = snapshot.rename(snapshot.with_name("f" * 40))
            with patch.dict(sys.modules, {"huggingface_hub": hub}), self.assertRaisesRegex(ValueError, "commit|revision"):
                neural.prepare_models(model_lock(), cache)

    def test_masked_pool_excludes_padding_and_normalizes_fp32(self):
        hidden = Tensor([[[1., 3.], [3., 5.], [900., 900.]],
                         [[3., 4.], [900., 900.], [900., 900.]]])
        pooled = neural.masked_average_pool(hidden, Tensor([[1, 1, 0], [1, 0, 0]]))
        np.testing.assert_allclose(pooled.numpy(), [[2., 4.], [3., 4.]])
        normalized = neural.normalized_rows(pooled.numpy())
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), [1, 1], rtol=1e-6)
        np.testing.assert_allclose(normalized[1], [.6, .8], rtol=1e-6)
        for values in ([[0., 0.]], [[np.nan, 1.]], [[np.inf, 1.]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                neural.normalized_rows(values)

    def test_candidate_scores_are_complete_raw_finite_and_stably_ordered(self):
        candidates = events("2", "10", *[str(value) for value in range(11, 24)])
        scores = [-4., -4., *[float(value) for value in range(13)]]
        ranked = neural.ranked_events(candidates, scores, "neural")
        self.assertEqual(len(ranked), 15)
        self.assertEqual([row.event_id for row in ranked[-2:]], ["10", "2"])
        self.assertEqual(ranked[-1].score, -4.)
        for bad in ([1.], [np.nan] * len(candidates), [np.inf] * len(candidates)):
            with self.assertRaises(ValueError):
                neural.ranked_events(candidates, bad, "neural")
        with self.assertRaises(ValueError):
            neural.ranked_events(events("2", "2"), [1., 2.], "neural")

    def test_e5_prefixes_alignment_raw_cosine_and_truncation_diagnostics(self):
        ranker = self.ranker()
        ranker._load = Mock()
        ranker._lengths = Mock(side_effect=[[9], [600, 12]])
        ranker._e5_embeddings = Mock(side_effect=[(np.array([[1., 0.]], dtype=np.float32), 9),
                                               (np.array([[-1., 0.], [.6, .8]], dtype=np.float32), 524)])
        ranked = ranker.score("e5_base_v2", "A title", events("20", "10"))
        self.assertEqual(ranker._e5_embeddings.call_args_list[0].args[0], ["query: A title"])
        self.assertEqual(ranker._e5_embeddings.call_args_list[1].args[0],
                         ["passage: Source text 20", "passage: Source text 10"])
        self.assertEqual([row.event_id for row in ranked], ["10", "20"])
        self.assertEqual(ranked[1].score, -1.)
        self.assertAlmostEqual(ranked[0].score, .6)
        diagnostic = ranker.diagnostics[0]
        self.assertEqual(diagnostic["candidate_event_ids"], ["20", "10"])
        self.assertEqual(diagnostic["candidate_truncated"], 1)
        self.assertFalse(diagnostic["query_truncated"])
        self.assertEqual(diagnostic["input_tokens_used"], 533)

    def test_bge_raw_pairs_logits_all_candidates_and_truncation(self):
        ranker = self.ranker()
        ranker._load = Mock()
        ranker._lengths = Mock(return_value=[5, 513, 512])
        ranker._bge_logits = Mock(return_value=(np.array([-4., 2., 2.]), 1029))
        ranked = ranker.score("bge_reranker_v2_m3", "A title", events("9", "2", "10"))
        ranker._lengths.assert_called_once_with(["A title"] * 3,
                                               pairs=["Source text 9", "Source text 2", "Source text 10"])
        self.assertEqual([row.event_id for row in ranked], ["10", "2", "9"])
        self.assertEqual([row.score for row in ranked], [2., 2., -4.])
        self.assertEqual(ranker.diagnostics[0]["candidate_truncated"], 1)
        self.assertEqual(ranker.diagnostics[0]["input_tokens_used"], 1029)

    def test_e5_batched_inference_masks_padding_and_records_tokens(self):
        ranker = self.ranker(batch_size=2)
        ranker._tokenizer = Tokenizer()
        ranker._torch = SimpleNamespace(inference_mode=Mock(side_effect=nullcontext))
        def forward(**batch):
            ids = batch["input_ids"].value.astype(np.float32)
            hidden = np.stack((ids, ids * 2), axis=-1)
            hidden[:, 2, :] = 900
            return SimpleNamespace(last_hidden_state=Tensor(hidden))
        ranker._model = Mock(side_effect=forward)
        embeddings, tokens = ranker._e5_embeddings(["abc", "abcde", "abcdefgh"])
        self.assertEqual(embeddings.shape, (3, 2))
        np.testing.assert_allclose(embeddings, np.tile([1 / np.sqrt(5), 2 / np.sqrt(5)], (3, 1)), rtol=1e-6)
        self.assertEqual(tokens, 6)
        self.assertEqual(ranker._torch.inference_mode.call_count, 2)
        self.assertEqual([len(call[0]) for call in ranker._tokenizer.calls], [2, 1])
        for _, kwargs in ranker._tokenizer.calls:
            self.assertTrue(kwargs["truncation"])
            self.assertEqual(kwargs["max_length"], 512)

    def test_bge_batches_pairs_with_longest_first_and_returns_raw_logits(self):
        ranker = self.ranker(batch_size=2)
        ranker._tokenizer = Tokenizer()
        ranker._torch = SimpleNamespace(inference_mode=Mock(side_effect=nullcontext))
        ranker._model = Mock(side_effect=lambda **batch: SimpleNamespace(logits=Tensor(
            [[-7.]] * len(batch["input_ids"].value))))
        scores, tokens = ranker._bge_logits("title", ["a", "bb", "ccc"])
        np.testing.assert_array_equal(scores, [-7, -7, -7])
        self.assertEqual(tokens, 6)
        self.assertEqual([call[1]["text_pair"] for call in ranker._tokenizer.calls], [["a", "bb"], ["ccc"]])
        for texts, kwargs in ranker._tokenizer.calls:
            self.assertEqual(texts, ["title"] * len(texts))
            self.assertEqual(kwargs["truncation"], "longest_first")
            self.assertEqual(kwargs["max_length"], 512)

    def test_load_uses_local_pinned_fp32_eval_and_switches_one_model(self):
        ranker = self.ranker()
        def model_factory():
            model = Mock()
            model.to.return_value = model
            return model
        e5, bge = model_factory(), model_factory()
        auto = SimpleNamespace(from_pretrained=Mock(return_value=e5))
        reranker = SimpleNamespace(from_pretrained=Mock(return_value=bge))
        tokenizer = SimpleNamespace(from_pretrained=Mock(return_value=object()))
        torch = SimpleNamespace(set_num_threads=Mock(), manual_seed=Mock(), float32="float32",
                                cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace())
        transformers = SimpleNamespace(AutoModel=auto, AutoModelForSequenceClassification=reranker,
                                       AutoTokenizer=tokenizer)
        def metadata(key, item, cache_dir, local_files_only):
            return {"snapshot_path": "/cache/snapshots/" + item["revision"], "revision": item["revision"]}
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                patch.object(neural.importlib.metadata, "version", return_value="fixture"), \
                patch.object(neural, "_prepare_one", side_effect=metadata):
            ranker._load("e5_base_v2")
            ranker._load("e5_base_v2")
            self.assertIs(ranker._model, e5)
            self.assertEqual(auto.from_pretrained.call_count, 1)
            ranker._load("bge_reranker_v2_m3")
            self.assertIs(ranker._model, bge)
        for factory, model in ((auto, e5), (reranker, bge)):
            kwargs = factory.from_pretrained.call_args.kwargs
            self.assertTrue(kwargs["local_files_only"])
            self.assertTrue(kwargs["use_safetensors"])
            self.assertFalse(kwargs["trust_remote_code"])
            self.assertEqual(kwargs["torch_dtype"], "float32")
            model.eval.assert_called_once()
            model.to.assert_called_once_with("cpu")
        ranker.close()
        self.assertIsNone(ranker._model)
        self.assertIn("tokenizers", ranker.metadata["runtime"]["versions"])
        self.assertEqual(set(ranker.metadata["models"]), set(model_lock()))


if __name__ == "__main__":
    unittest.main()
