# SPDX-License-Identifier: Apache-2.0
"""Offline receipt persistence under missing metrics, faults, and retries."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest



def _admission_config(directory, kind):
    import json
    directory = Path(directory)
    doc = {
        "schema": "szl.forge.wave-admission/v1",
        "kind": kind,
        "rights": "ADMITTED_FOR_TRAINING" if kind == "dpo" else "ADMITTED_FOR_EVALUATION",
        "recipe_sha256": "a" * 64,
        "authorization": {
            "decision": "ALLOW",
            "scope": kind,
            "expires_at": "2099-01-01T00:00:00Z",
            "revoked": False,
        },
    }
    if kind == "dpo":
        doc.update({
            "model": {"id": "ExampleOrg/student", "revision": "b" * 40},
            "dataset": {"id": "ExampleOrg/data", "revision": "c" * 40},
            "train_sha256": "d" * 64,
            "holdout_sha256": "e" * 64,
            "preference_fields": ["prompt", "chosen", "rejected"],
        })
    else:
        doc.update({
            "models": [{"id": "org/test", "revision": "b" * 40}],
            "scorer": "verbatim",
            "template": "chat",
            "decoding": "greedy",
        })
    path = directory / f"{kind}-admission.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path

def _load(name):
    path = Path(__file__).resolve().parents[1] / "training" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compat = _load("trainer_compat")


@pytest.mark.parametrize("value", [None, 0.0, 1.23])
def test_run_metrics_and_readback(tmp_path, value):
    path = tmp_path / "train-receipt.json"
    fields = {"stage": "SFT", "steps": 15, "holdout_sha256": "d" * 64}
    result = SimpleNamespace(training_loss=value) if value is not None else None
    digest = compat.finalize_training_receipt(path, fields, result)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    actual = json.loads(path.read_bytes())
    assert actual["schema"] == "szl.forge.training-run/v2"
    assert actual["final_loss"] == value
    assert actual["final_loss_status"] == ("UNKNOWN" if value is None else "MEASURED")
    assert actual["evaluation_status"] == "NOT_RUN"
    assert actual["training_authorization"].endswith("NOT_A_PROMOTION")
    assert actual["holdout_sha256"] == fields["holdout_sha256"]
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "1", True])
def test_invalid_measurement_cannot_finalize(tmp_path, value):
    with pytest.raises(ValueError, match="TRAINING_LOSS"):
        compat.finalize_training_receipt(
            tmp_path / "train-receipt.json", {"stage": "DPO"}, SimpleNamespace(training_loss=value)
        )
    assert not list(tmp_path.iterdir())


def test_nonfinite_nested_record_refused_before_io(tmp_path):
    with pytest.raises(ValueError):
        compat.write_wave_receipt(tmp_path / "new" / "r.json", {"nested": [float("nan")]})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("content", [b'{"schema":"v1","signature":"old"}\n', b'{"interrupted":'])
def test_existing_legacy_or_truncated_bytes_preserved(tmp_path, content):
    path = tmp_path / "train-receipt.json"
    path.write_bytes(content)
    with pytest.raises(FileExistsError, match="RECEIPT_CONFLICT"):
        compat.write_wave_receipt(path, {"stage": "SFT"})
    assert path.read_bytes() == content
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("failure", ["fsync", "rename" if os.name == "nt" else "link"])
def test_interrupted_commit_leaves_no_final_receipt(tmp_path, monkeypatch, failure):
    def fail(*args):
        raise OSError("interrupted")
    monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="interrupted"):
        compat.write_wave_receipt(tmp_path / "eval.json", {"schema": "szl.model-eval/v1"})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("at_stage", [True, False])
def test_readback_mismatch_never_reports_success(tmp_path, monkeypatch, at_stage):
    original = Path.read_bytes
    path = tmp_path / "eval.json"

    def truncated_read(p):
        data = original(p)
        return data[:-1] if (p != path) == at_stage else data

    monkeypatch.setattr(Path, "read_bytes", truncated_read)
    with pytest.raises(OSError, match="MISMATCH"):
        compat.write_wave_receipt(path, {"schema": "szl.model-eval/v1"})
    assert path.exists() is not at_stage
    assert not list(tmp_path.glob("*.tmp"))


def test_contending_writers_and_idempotent_replay(tmp_path):
    path = tmp_path / "eval.json"

    def write(i):
        try:
            return compat.write_wave_receipt(path, {"index": i, "schema": "szl.model-eval/v1"})
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(write, range(8)))
    winner = json.loads(path.read_bytes())["index"]
    assert sum(value is not None for value in outcomes) == 1
    assert outcomes[winner] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert write(winner) == outcomes[winner]
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("models", ["", ",", "org/test,,org/name", "org/test, org/test"])
def test_eval_cannot_silently_drop_requested_models(tmp_path, monkeypatch, capsys, models):
    path = tmp_path / "out.json"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = _admission_config(tmp_path, "eval")
    import json
    doc = json.loads(cfg.read_text())
    doc["models"] = [{"id": part.strip(), "revision": "b" * 40} for part in models.split(",")] if models else []
    cfg.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["eval", "--config", str(cfg), "--out", str(path)])
    with pytest.raises(SystemExit):
        _load("eval_wave").main()
    assert "EVAL_ADMISSION_REJECTED" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize("entrypoint", ["eval_wave", "dpo_wave"])
def test_prior_receipt_stops_before_model_access(tmp_path, monkeypatch, entrypoint):
    path = tmp_path / "train-receipt.json"
    path.write_bytes(b"preserve")
    args = ["--config", str(_admission_config(tmp_path, "eval")), "--out", str(path)]
    if entrypoint == "dpo_wave":
        args = ["--config", str(_admission_config(tmp_path, "dpo")), "--out", str(tmp_path)]
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", [entrypoint, *args])
    with pytest.raises(FileExistsError, match="RECEIPT_EXISTS"):
        _load(entrypoint).main()
    assert path.read_bytes() == b"preserve"
