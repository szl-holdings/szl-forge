# SPDX-License-Identifier: Apache-2.0
"""DPO must bind operator rights and disjoint inputs before model access."""
from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "training" / "dpo_wave.py"
SPEC = importlib.util.spec_from_file_location("dpo_corpus_test", SOURCE)
DPO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DPO)


def write_rows(path, rows):
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def pair(prompt):
    return {"prompt": prompt, "chosen": "yes", "rejected": "no"}


@pytest.fixture
def manifest(tmp_path):
    return {
        "schema": "szl.forge.wave-admission/v1",
        "kind": "dpo",
        "rights": "ADMITTED_FOR_TRAINING",
        "authorization": {
            "decision": "ALLOW", "scope": "dpo", "expires_at": "2099-01-01T00:00:00Z",
        },
        "model": {"id": "Synthetic/student", "revision": "a" * 40},
        "recipe_sha256": "b" * 64,
        "dataset": {"id": "Synthetic/pairs", "revision": "c" * 40, "split": "train"},
        "preference_fields": ["prompt", "chosen", "rejected"],
        "train_jsonl": "pairs.jsonl",
        "holdout_jsonl": "held.jsonl",
        "train_sha256": write_rows(tmp_path / "pairs.jsonl", [pair("one"), pair("café\nline")]),
        "holdout_sha256": write_rows(tmp_path / "held.jsonl", [{"prompt": "three"}]),
        "admission": "operator.json",
    }


def operator(tmp_path, doc, **changes):
    receipt = {
        "schema": "szl.forge.training-admission/v1",
        "rights": "ADMITTED_FOR_TRAINING",
        "commercial_use": "ADMITTED",
        "basis": "OPERATOR_ADMISSION_RECEIPT",
        "license": "Synthetic-only",
        "dataset_id": doc["dataset"]["id"],
        "revision": doc["dataset"]["revision"],
        "split": "train",
        "corpus_sha256": doc["train_sha256"],
        "holdout_sha256": doc["holdout_sha256"],
    }
    receipt.update(changes)
    (tmp_path / "operator.json").write_text(json.dumps(receipt), encoding="utf-8")


@pytest.fixture
def reject(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "wave.json"
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["dpo_wave", "--config", str(cfg), "--out", str(out)])
    # No environment lookup is possible through this stand-in.
    monkeypatch.setattr(DPO, "os", SimpleNamespace())

    def check(doc, code):
        cfg.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(SystemExit) as caught:
            DPO.main()
        assert caught.value.code == 1
        err = capsys.readouterr().err
        assert "DPO_ADMISSION_REJECTED" in err and code in err
        assert "café" not in err
        assert not out.exists()

    return check


def test_consumes_only_the_admitted_snapshot(tmp_path, manifest):
    operator(tmp_path, manifest)
    rows = DPO._admit_corpus(manifest, tmp_path)
    write_rows(tmp_path / "pairs.jsonl", [pair("three")])
    assert rows == [pair("one"), pair("café\nline")]


@pytest.mark.parametrize("field,value,code", [
    ("commercial_use", "UNKNOWN", "LAUNCH_RIGHTS_NOT_ADMITTED"),
    ("basis", "PUBLIC_CARD", "LAUNCH_RIGHTS_NOT_ADMITTED"),
    ("license", " ", "LAUNCH_RIGHTS_NOT_ADMITTED"),
    ("rights", "HELD", "LAUNCH_RIGHTS_NOT_ADMITTED"),
    ("dataset_id", "Synthetic/other", "LAUNCH_ADMISSION_MISMATCH"),
    ("revision", "d" * 40, "LAUNCH_ADMISSION_MISMATCH"),
    ("split", "test", "LAUNCH_ADMISSION_MISMATCH"),
    ("corpus_sha256", "0" * 64, "LAUNCH_ADMISSION_MISMATCH"),
    ("holdout_sha256", "0" * 64, "LAUNCH_HOLDOUT_PIN_MISMATCH"),
    ("holdout_sha256", None, "LAUNCH_HOLDOUT_PIN_MISSING"),
])
def test_receipt_must_authorize_both_files(tmp_path, manifest, reject, field, value, code):
    operator(tmp_path, manifest, **{field: value})
    reject(manifest, code)


def test_rights_string_alone_is_insufficient(manifest, reject):
    manifest.pop("admission")
    reject(manifest, "LAUNCH_ADMISSION_MISSING")


@pytest.mark.parametrize("listed", [False, True])
def test_denied_even_with_matching_receipt(tmp_path, manifest, reject, listed):
    denied = "szlholdings/SZL-Quant-SFT-V1"
    if listed:
        manifest["datasets"] = [{"id": denied}]
    else:
        manifest["dataset"]["id"] = denied
    operator(tmp_path, manifest)
    reject(manifest, "LAUNCH_DATASET_DENIED")


@pytest.mark.parametrize("digest", [None, "short", "A" * 64])
def test_train_pin_required(manifest, reject, digest):
    if digest is None:
        manifest.pop("train_sha256")
    else:
        manifest["train_sha256"] = digest
    reject(manifest, "ADMISSION_TRAIN_PIN_MISSING")


@pytest.mark.parametrize("key", ["train_jsonl", "holdout_jsonl"])
def test_replacement_after_review(tmp_path, manifest, reject, key):
    operator(tmp_path, manifest)
    write_rows(tmp_path / manifest[key], [pair("replacement")])
    reject(manifest, "ADMISSION_HASH_MISMATCH")


@pytest.mark.parametrize("held", [
    {"prompt": " café\nline ", "chosen": "different", "rejected": "answer"},
    {"messages": [{"role": "user", "content": "cafe\u0301\r\nline"}]},
    {"prompt": [{"role": "user", "content": "café\nline"},
                {"role": "assistant", "content": "another response"}]},
])
def test_overlap_despite_distinct_hashes(tmp_path, manifest, reject, held):
    manifest["holdout_sha256"] = write_rows(tmp_path / "held.jsonl", [{"prompt": "ok"}, held])
    operator(tmp_path, manifest)
    reject(manifest, "LAUNCH_HOLDOUT_OVERLAP")


@pytest.mark.parametrize("held", [[], [{}], [{"prompt": " "}], [{"messages": []}],
                                   [{"prompt": "one", "messages": []}]])
def test_unverifiable_holdout_fails_closed(tmp_path, manifest, reject, held):
    manifest["holdout_sha256"] = write_rows(tmp_path / "held.jsonl", held)
    operator(tmp_path, manifest)
    reject(manifest, "DPO_HOLDOUT_INVALID")


def test_local_hash_cannot_replace_dataset_identity(tmp_path, manifest, reject):
    operator(tmp_path, manifest)
    manifest["dataset"] = {"path": "pairs.jsonl", "sha256": manifest["train_sha256"]}
    reject(manifest, "LAUNCH_PIN_NOT_IMMUTABLE")


def test_local_pin_cannot_redirect_train_file(tmp_path, manifest, reject):
    operator(tmp_path, manifest)
    manifest["dataset"].update(path="held.jsonl", sha256=manifest["holdout_sha256"])
    reject(manifest, "LAUNCH_ADMISSION_MISMATCH")


def test_split_must_be_train(tmp_path, manifest, reject):
    operator(tmp_path, manifest)
    manifest["dataset"]["split"] = "validation"
    reject(manifest, "LAUNCH_SPLIT_NOT_TRAIN")


def test_missing_reference_is_not_disjoint(tmp_path, manifest, reject):
    operator(tmp_path, manifest)
    manifest["holdout_jsonl"] = "absent.jsonl"
    reject(manifest, "DPO_HOLDOUT_INVALID")


def test_missing_preference_in_later_row(tmp_path, manifest, reject):
    manifest["train_sha256"] = write_rows(
        tmp_path / "pairs.jsonl", [pair("one"), {"prompt": "two", "chosen": "ok"}],
    )
    operator(tmp_path, manifest)
    reject(manifest, "DPO_CORPUS_INVALID")


def chat_pair():
    return {
        "prompt": [{"role": "user", "content": " three "}],
        "chosen": [{"role": "assistant", "content": "yes"}],
        "rejected": [{"role": "assistant", "content": "no"}],
    }


def test_chat_preference_overlaps_plain_reference(tmp_path, manifest, reject):
    manifest["train_sha256"] = write_rows(tmp_path / "pairs.jsonl", [chat_pair()])
    operator(tmp_path, manifest)
    reject(manifest, "LAUNCH_HOLDOUT_OVERLAP")


@pytest.mark.parametrize("field", ["chosen", "rejected"])
def test_completion_cannot_hide_heldout_user_turn(tmp_path, manifest, reject, field):
    chat = chat_pair()
    chat["prompt"][0]["content"] = "other"
    chat[field].insert(0, {"role": "user", "content": "three"})
    manifest["train_sha256"] = write_rows(tmp_path / "pairs.jsonl", [chat])
    operator(tmp_path, manifest)
    reject(manifest, "DPO_CORPUS_INVALID")


def test_disjoint_chat_with_assistant_completions(tmp_path, manifest):
    chat = chat_pair()
    chat["prompt"][0]["content"] = "other"
    manifest["train_sha256"] = write_rows(tmp_path / "pairs.jsonl", [chat])
    operator(tmp_path, manifest)
    assert DPO._admit_corpus(manifest, tmp_path) == [chat]


def test_text_prompt_cannot_delegate_input_to_chat_completions(tmp_path, manifest, reject):
    row = chat_pair()
    row["prompt"] = "other"
    manifest["train_sha256"] = write_rows(tmp_path / "pairs.jsonl", [row])
    operator(tmp_path, manifest)
    reject(manifest, "DPO_CORPUS_INVALID")


@pytest.mark.parametrize("source", ["hub", "local", "corrupt-local"])
def test_direct_dpo_checks_the_admitted_model(
    tmp_path, manifest, monkeypatch, capsys, source
):
    if source != "hub":
        weights = tmp_path / "model.bin"
        weights.write_bytes(b"fixture")
        manifest["model"] = {
            "path": weights.name, "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        }
        if source == "corrupt-local":
            weights.write_bytes(b"changed")
    operator(tmp_path, manifest)
    cfg, out = tmp_path / "wave.json", tmp_path / "out"
    cfg.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    monkeypatch.setattr(sys, "argv", ["dpo_wave", "--config", str(cfg), "--out", str(out)])
    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        id="Synthetic/student", sha="a" * 40, siblings=[
            SimpleNamespace(rfilename="adapter_config.json"),
            SimpleNamespace(rfilename="adapter_model.safetensors", size=100, lfs=None),
        ],
    )
    factory = Mock(return_value=api)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=factory))
    real_import = builtins.__import__

    class ModelImport(Exception):
        pass

    def guard(name, *args, **kwargs):
        if name in {"unsloth", "torch"}:
            raise ModelImport(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    if source == "local":
        with pytest.raises(ModelImport, match="unsloth"):
            DPO.main()
    else:
        with pytest.raises(SystemExit) as exc:
            DPO.main()
        assert exc.value.code == 1
        code = "PREFLIGHT_MODEL_ADAPTER_INTEGRITY" if source == "hub" else "ADMISSION_HASH_MISMATCH"
        assert code in capsys.readouterr().err
    if source == "hub":
        factory.assert_called_once_with(token="synthetic")
        api.model_info.assert_called_once_with(
            "Synthetic/student", revision="a" * 40, files_metadata=True
        )
    else:
        factory.assert_not_called()
    assert not out.exists()
