"""Pinned, inference-only E5 and BGE scorers for the AfD supplemental study.

Imports of torch, transformers and huggingface_hub are lazy. The classical
experiment environment can therefore validate protocols and run fixture tests
without installing neural-model dependencies.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import platform
import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from kgor.methods.base import ScoredEvent


MODEL_REPOSITORIES = {
    "e5_base_v2": "intfloat/e5-base-v2",
    "bge_reranker_v2_m3": "BAAI/bge-reranker-v2-m3",
}
# These two locked revisions each publish one unsharded safetensors file.
# The hub can return an existing, partial snapshot directory when a repository
# listing fails. Resolve required files individually against the exact commit.
COMMON_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
VOCAB_FILES = {"e5_base_v2": "vocab.txt", "bge_reranker_v2_m3": "sentencepiece.bpe.model"}


def checked_lock(lock: dict) -> dict:
    models = deepcopy(lock.get("models", lock))
    if set(models) != set(MODEL_REPOSITORIES):
        raise ValueError("The model lock must contain exactly the E5 and BGE baselines")
    for key, expected_repo in MODEL_REPOSITORIES.items():
        item = models[key]
        if item.get("repo_id") != expected_repo:
            raise ValueError(f"{key}: unexpected model repository")
        if not re.fullmatch(r"[0-9a-f]{40}", item.get("revision", "")):
            raise ValueError(f"{key}: revision must be an exact 40-character commit SHA")
        if "weights_sha256" in item and not re.fullmatch(r"[0-9a-f]{64}", item["weights_sha256"]):
            raise ValueError(f"{key}: invalid weights_sha256 in model lock")
        if item.get("max_length") != 512:
            raise ValueError(f"{key}: the fixed protocol requires max_length=512")
    return models


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_one(model_key: str, item: dict, cache_dir: Path, local_files_only: bool) -> dict:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Neural dependencies are missing; prepare the dedicated neural environment first") from exc
    snapshot, files = None, {}
    for name in (*COMMON_FILES, VOCAB_FILES[model_key], "model.safetensors"):
        if name == "model.safetensors":
            print(f"{model_key}: preparing {name} at {item['revision']}", flush=True)
        try:
            path = Path(hf_hub_download(
                repo_id=item["repo_id"], filename=name, revision=item["revision"],
                cache_dir=str(cache_dir), local_files_only=local_files_only,
                resume_download=True, etag_timeout=30, token=False,
            ))
        except OSError as exc:
            reason = "missing from the offline cache" if local_files_only else "could not retrieve from cache or Hub"
            raise RuntimeError(f"{model_key}: {name} {reason} at {item['revision']} ({type(exc).__name__})") from exc
        # In the hub cache the file itself is usually a symlink into blobs/.
        directory = path.parent.resolve()
        if directory.name != item["revision"] or (snapshot is not None and directory != snapshot):
            raise ValueError(f"{model_key}: {name} does not match the locked commit")
        snapshot = directory
        if path.name != name or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"{model_key}: missing or empty {name} in {snapshot}")
        files[name] = file_sha256(path)
    if "weights_sha256" in item and files["model.safetensors"] != item["weights_sha256"]:
        raise ValueError(f"{model_key}: SHA256 mismatch for model.safetensors in {snapshot}")
    print(f"{model_key}: verified {len(files)} files, model.safetensors SHA256 {files['model.safetensors']}", flush=True)
    return {
        "repo_id": item["repo_id"], "revision": item["revision"],
        "snapshot_path": str(snapshot), "files_sha256": files,
        "file_sizes": {name: (snapshot / name).stat().st_size for name in files},
        "max_length": 512, "trust_remote_code": False, "weight_format": "safetensors",
    }


def prepare_models(lock: dict, cache_dir: Path, local_files_only: bool = False) -> dict:
    """Download pinned safetensors/tokenizer files and return their fingerprints."""
    models = checked_lock(lock)
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return {key: _prepare_one(key, item, cache_dir, local_files_only) for key, item in models.items()}


def masked_average_pool(last_hidden_state, attention_mask):
    """Mean over nonpadding positions, preserving the tensor implementation."""
    hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)[..., None]


def normalized_rows(values: np.ndarray) -> np.ndarray:
    """L2 normalization in FP32, also used by tensor-independent fixture tests."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid embedding matrix")
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("Model produced an invalid embedding norm")
    return values / norm


def ranked_events(events, scores, component: str):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    ids = [event.event_id for event in events]
    if len(ids) != len(set(ids)) or len(ids) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing, duplicate or nonfinite candidate score")
    result = [ScoredEvent(eid, float(score), {component: float(score)}) for eid, score in zip(ids, scores)]
    return sorted(result, key=lambda row: (-row.score, row.event_id))


class NeuralRanker:
    """Score every supplied candidate; keep only one model resident at a time.

    ``score`` returns all candidates, not Top-10. The caller owns candidate
    visibility and the top-k selection. ``diagnostics`` records token lengths
    aligned to the original candidate order for each call. ``metadata`` binds
    actual snapshot files and inference versions to the resulting experiment.
    """

    def __init__(self, lock: dict, cache_dir: Path, device="cpu", batch_size=8,
                 threads=1, local_files_only=False):
        self.lock = checked_lock(lock)
        if not isinstance(batch_size, int) or batch_size < 1 or not isinstance(threads, int) or threads < 1:
            raise ValueError("Batch size and thread count must be positive integers")
        if not re.fullmatch(r"cpu|auto|cuda(?::[0-9]+)?", str(device)):
            raise ValueError("Device must be cpu, auto, cuda or cuda:N")
        self.cache_dir = Path(cache_dir).resolve()
        self.requested_device = str(device)
        self.device = str(device)
        self.batch_size = batch_size
        self.threads = threads
        self.local_files_only = local_files_only
        self._torch = self._model = self._tokenizer = self._model_key = None
        self.metadata = {"models": {}, "runtime": {
            "requested_device": str(device), "dtype": "float32", "batch_size": batch_size,
            "threads": threads, "training": False, "seed": 13,
            "python_version": platform.python_version(), "platform": platform.platform(),
            "e5_score": "L2-normalized masked-mean embeddings; raw cosine similarity",
            "bge_score": "raw query-passage relevance logit; no sigmoid",
            "pair_truncation": "longest_first", "max_length": 512,
        }}
        self.diagnostics = []

    def _load(self, model_key: str):
        if model_key not in self.lock:
            raise ValueError(f"Unknown neural method: {model_key}")
        if self._model_key == model_key:
            return
        self.close()
        try:
            import torch
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Neural dependencies are missing; prepare the dedicated neural environment first") from exc
        self._torch = torch
        torch.set_num_threads(self.threads)
        torch.manual_seed(13)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if self.requested_device == "auto" else self.requested_device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable in this Python environment")
        if hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        self.metadata["runtime"].update(device=self.device, versions={
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "huggingface_hub", "numpy", "safetensors", "tokenizers")
        })
        started = time.perf_counter()
        if model_key not in self.metadata["models"]:
            self.metadata["models"][model_key] = _prepare_one(
                model_key, self.lock[model_key], self.cache_dir, self.local_files_only)
        snapshot = self.metadata["models"][model_key]["snapshot_path"]
        self._tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, use_fast=True)
        factory = AutoModel if model_key == "e5_base_v2" else AutoModelForSequenceClassification
        self._model = factory.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.float32,
        ).to(self.device)
        self._model.eval()
        self._model_key = model_key
        self.metadata["models"][model_key]["load_seconds"] = time.perf_counter() - started

    def _lengths(self, texts, pairs=None):
        encoded = self._tokenizer(texts, text_pair=pairs, add_special_tokens=True,
                                  padding=False, truncation=False, return_length=True)
        lengths = encoded.get("length")
        if lengths is None:
            lengths = [len(ids) for ids in encoded["input_ids"]]
        return [int(value) for value in lengths]

    def _e5_embeddings(self, texts):
        vectors, tokens_used = [], 0
        for start in range(0, len(texts), self.batch_size):
            batch = self._tokenizer(texts[start:start + self.batch_size], padding=True,
                                    truncation=True, max_length=512, return_tensors="pt")
            tokens_used += int(batch["attention_mask"].sum().item())
            batch = {name: value.to(self.device) for name, value in batch.items()}
            with self._torch.inference_mode():
                output = self._model(**batch)
                pooled = masked_average_pool(output.last_hidden_state, batch["attention_mask"])
                vectors.append(pooled.float().cpu().numpy())
        return normalized_rows(np.concatenate(vectors, axis=0)), tokens_used

    def _bge_logits(self, query, passages):
        logits, tokens_used = [], 0
        for start in range(0, len(passages), self.batch_size):
            texts = passages[start:start + self.batch_size]
            batch = self._tokenizer([query] * len(texts), text_pair=texts, padding=True,
                                    truncation="longest_first", max_length=512, return_tensors="pt")
            tokens_used += int(batch["attention_mask"].sum().item())
            batch = {name: value.to(self.device) for name, value in batch.items()}
            with self._torch.inference_mode():
                output = self._model(**batch).logits.reshape(-1).float().cpu().numpy()
            if len(output) != len(texts):
                raise ValueError("Reranker must produce one scalar logit per candidate")
            logits.extend(float(value) for value in output)
        return np.asarray(logits, dtype=float), tokens_used

    def score(self, model_key: str, query: str, events):
        if not events or not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonempty query and candidate set")
        if len({event.event_id for event in events}) != len(events):
            raise ValueError("Duplicate candidate IDs")
        if any(not event.text.strip() for event in events):
            raise ValueError("Empty candidate text")
        self._load(model_key)
        started = time.perf_counter()
        diagnostic = {
            "model_key": model_key, "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "candidate_count": len(events), "candidate_event_ids": [event.event_id for event in events],
            "max_length": 512,
        }
        if model_key == "e5_base_v2":
            query_text = "query: " + query
            passages = ["passage: " + event.text for event in events]
            query_length = self._lengths([query_text])[0]
            lengths = self._lengths(passages)
            query_vector, query_tokens = self._e5_embeddings([query_text])
            vectors, passage_tokens = self._e5_embeddings(passages)
            scores = (vectors @ query_vector[0]).astype(float)
            diagnostic.update(query_tokens_untruncated=query_length, query_truncated=query_length > 512,
                              candidate_tokens_untruncated=lengths,
                              candidate_truncated=sum(value > 512 for value in lengths),
                              input_tokens_used=query_tokens + passage_tokens)
        else:
            passages = [event.text for event in events]
            lengths = self._lengths([query] * len(passages), pairs=passages)
            scores, tokens_used = self._bge_logits(query, passages)
            diagnostic.update(pair_tokens_untruncated=lengths,
                              candidate_truncated=sum(value > 512 for value in lengths),
                              input_tokens_used=tokens_used)
        result = ranked_events(events, scores, model_key)
        diagnostic["inference_seconds"] = time.perf_counter() - started
        self.diagnostics.append(diagnostic)
        return result

    def close(self):
        self._model = self._tokenizer = self._model_key = None
        gc.collect()
        if self._torch is not None and self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()
