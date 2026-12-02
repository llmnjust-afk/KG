"""The real-corpus adapter: mapping, derived labels, citation edges."""

import json

import pytest

from kgor.data.afd import convert
from kgor.data.io import load_corpus


def _utt(cid, uid, ts, kind, label, text, speaker, cites=()):
    return {
        "id": uid, "conversation_id": cid, "text": text, "speaker": speaker,
        "timestamp": ts, "reply-to": None, "vectors": [],
        "meta": {"type": kind, "label": label, "raw_label": label,
                 "citations": list(cites)},
    }


@pytest.fixture()
def afd_dir(tmp_path):
    rows = [_utt("c1", "n1", 1_500_000_000, "nomination", None, "Delete per WP:N.", "a")]
    # delete, delete, delete, delete then keep x6 -> early +, late -
    for i in range(4):
        rows.append(_utt("c1", f"d{i}", 1_500_000_000 + 86400 * (i + 1), "vote",
                         "delete", f"delete rationale {i}", f"u{i}"))
    for i in range(6):
        rows.append(_utt("c1", f"k{i}", 1_500_000_000 + 86400 * (i + 6), "vote",
                         "keep", f"keep rationale {i}", f"v{i}",
                         cites=("d0",) if i == 0 else ()))
    rows.append(_utt("c2", "m1", 1_500_100_000, "nomination", None, "Delete.", "b"))
    # alternating votes: no majority flip, so this is a genuine negative
    for i in range(12):
        rows.append(_utt("c2", f"e{i}", 1_500_100_000 + 3600 * i, "vote",
                         "delete" if i % 2 == 0 else "keep", "short", f"w{i}"))
    src = tmp_path / "src"
    src.mkdir()
    with open(src / "utterances.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return src


def test_labels_are_derived_by_the_documented_rule(afd_dir, tmp_path):
    out = tmp_path / "corpus"
    manifest = convert(afd_dir, out, min_votes=10, keep_negatives=0)
    assert manifest["counts"]["queries"] == 1          # the negative is dropped
    corpus = load_corpus(out)
    gold = corpus.gold["q:c1"]
    assert gold.reversal_label == "pos_to_neg"          # delete-majority -> keep
    assert gold.evidence_event_ids == []                # attribution not annotated


def test_stance_and_citation_edges(afd_dir, tmp_path):
    out = tmp_path / "corpus"
    convert(afd_dir, out, min_votes=10, keep_negatives=0)
    corpus = load_corpus(out)
    stances = [o.stance for o in corpus.observations if o.object_id == "afd:c1"]
    assert stances.count(1) == 4 and stances.count(-1) == 6
    citing = [e for e in corpus.events if e.citations]
    assert citing and citing[0].citations == ["d0"]


def test_negatives_are_kept_so_abstention_is_scored(afd_dir, tmp_path):
    out = tmp_path / "corpus"
    manifest = convert(afd_dir, out, min_votes=10, keep_negatives=5)
    assert manifest["stats"]["negatives_kept"] == 1
    corpus = load_corpus(out)
    assert manifest["counts"]["queries"] == 2
    assert corpus.gold["q:c2"].reversal_label == "none"
    assert corpus.gold["q:c2"].reversal_time is None
