# SPDX-License-Identifier: Apache-2.0
"""FORGE-01: DPO and eval admission stops before model import, credentials, or writes."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ADMISSION = load("szl_wave_admission_test", "training/wave_admission.py")


def dpo_doc(**over):
    doc = {
        "schema": "szl.forge.wave-admission/v1",
        "kind": "dpo",
        "rights": "ADMITTED_FOR_TRAINING",
        "recipe_sha256": "a" * 64,
        "model": {"id": "ExampleOrg/student", "revision": "b" * 40},
        "dataset": {"id": "ExampleOrg/data", "revision": "c" * 40},
        "train_sha256": "d" * 64,
        "holdout_sha256": "e" * 64,
        "preference_fields": ["prompt", "chosen", "rejected"],
        "authorization": {
            "decision": "ALLOW",
            "scope": "dpo",
            "expires_at": "2099-01-01T00:00:00Z",
            "revoked": False,
        },
    }
    doc.update(over)
    return doc


def eval_doc(**over):
    doc = {
        "schema": "szl.forge.wave-admission/v1",
        "kind": "eval",
        "rights": "ADMITTED_FOR_EVALUATION",
        "recipe_sha256": "a" * 64,
        "models": [{"id": "org/test", "revision": "b" * 40}],
        "scorer": "verbatim",
        "template": "chat",
        "decoding": "greedy",
        "authorization": {
            "decision": "ALLOW",
            "scope": "eval",
            "expires_at": "2099-01-01T00:00:00Z",
            "revoked": False,
        },
    }
    doc.update(over)
    return doc


def test_valid_dpo_and_eval_manifests_are_admitted(tmp_path):
    assert ADMISSION.evaluate(dpo_doc(), config_dir=tmp_path, expected_kind="dpo")["ok"]
    assert ADMISSION.evaluate(eval_doc(), config_dir=tmp_path, expected_kind="eval")["ok"]


@pytest.mark.parametrize(
    "over,code",
    [
        ({"model": {"id": "ExampleOrg/student", "revision": "main"}}, "ADMISSION_PIN_NOT_IMMUTABLE"),
        ({"dataset": {"id": "ExampleOrg/data"}}, "ADMISSION_PIN_NOT_IMMUTABLE"),
        ({"holdout_sha256": "d" * 64}, "ADMISSION_HOLDOUT_REUSED"),
        ({"rights": "REVOKED"}, "ADMISSION_RIGHTS_NOT_ADMITTED"),
        ({"recipe_sha256": "nope"}, "ADMISSION_RECIPE_PIN_MISSING"),
        ({"authorization": {"decision": "ALLOW", "scope": "sft", "expires_at": "2099-01-01T00:00:00Z"}}, "ADMISSION_SCOPE_MISMATCH"),
        ({"authorization": {"decision": "ALLOW", "scope": "dpo", "expires_at": "2020-01-01T00:00:00Z"}}, "ADMISSION_AUTHORIZATION_EXPIRED"),
        ({"authorization": {"decision": "ALLOW", "scope": "dpo", "expires_at": "2099-01-01T00:00:00Z", "revoked": True}}, "ADMISSION_AUTHORIZATION_REVOKED"),
        ({"authorization": {"decision": "ALLOW", "scope": "dpo", "expires_at": "2099-01-01T00:00:00Z", "self_authorized": True}}, "ADMISSION_SELF_AUTHORIZED"),
    ],
)
def test_invalid_dpo_manifests_are_rejected(tmp_path, over, code):
    decision = ADMISSION.evaluate(dpo_doc(**over), config_dir=tmp_path, expected_kind="dpo")
    assert not decision["ok"]
    assert code in decision["codes"]


def test_eval_duplicate_and_missing_revision_rejected(tmp_path):
    dup = eval_doc(models=[
        {"id": "org/test", "revision": "b" * 40},
        {"id": "org/test", "revision": "b" * 40},
    ])
    decision = ADMISSION.evaluate(dup, config_dir=tmp_path, expected_kind="eval")
    assert "ADMISSION_DUPLICATE_MODEL" in decision["codes"]
    missing = eval_doc(models=[{"id": "org/test"}])
    decision = ADMISSION.evaluate(missing, config_dir=tmp_path, expected_kind="eval")
    assert "ADMISSION_PIN_NOT_IMMUTABLE" in decision["codes"]


def test_local_artifact_hash_mismatch_rejected(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"weights")
    doc = dpo_doc(model={"path": "model.bin", "sha256": "0" * 64})
    decision = ADMISSION.evaluate(doc, config_dir=tmp_path, expected_kind="dpo")
    assert "ADMISSION_HASH_MISMATCH" in decision["codes"]


def test_bare_cli_ids_are_not_a_launch_path(tmp_path, monkeypatch):
    dpo = load("dpo_bare", "training/dpo_wave.py")
    monkeypatch.setattr(sys, "argv", [
        "dpo_wave.py", "--model", "ExampleOrg/student", "--dataset", "ExampleOrg/data",
        "--out", str(tmp_path / "out"),
    ])
    with pytest.raises(SystemExit):
        dpo.main()
    assert not (tmp_path / "out").exists()


def test_rejected_config_stops_before_token_and_writes(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "bad.json"
    cfg.write_text(json.dumps(dpo_doc(model={"id": "ExampleOrg/student", "revision": "main"})))
    dpo = load("dpo_reject", "training/dpo_wave.py")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["dpo_wave.py", "--config", str(cfg), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as caught:
        dpo.main()
    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert "DPO_ADMISSION_REJECTED" in err
    assert "HF_TOKEN" not in err
    assert not (tmp_path / "out").exists()
