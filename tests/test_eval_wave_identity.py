# SPDX-License-Identifier: Apache-2.0
"""Offline identity checks for eval wave receipts."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _load_wave():
    path = Path(__file__).resolve().parents[1] / "training" / "eval_wave.py"
    spec = importlib.util.spec_from_file_location("eval_wave", path)
    wave = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wave)
    return wave


def _recipe(wave):
    path = Path(__file__).resolve().parents[1] / "training" / "wave_admission.py"
    spec = importlib.util.spec_from_file_location("wave_admission", path)
    admission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(admission)
    return admission.recipe_digest("eval", {"max_new_tokens": 200, "probes": wave.PROBES})


FIRST = "a" * 40
SECOND = "a" * 39 + "b"
REPO = "org/model"


@pytest.mark.parametrize("skip_second", [False, True])
def test_same_repo_preserves_both_revisions(tmp_path, monkeypatch, skip_second):
    wave = _load_wave()
    config = tmp_path / "config.json"
    out = tmp_path / "receipt.json"
    models = [{"id": REPO, "revision": rev} for rev in (FIRST, SECOND)]
    manifest = {
        "schema": "szl.forge.wave-admission/v1",
        "kind": "eval",
        "rights": "ADMITTED_FOR_EVALUATION",
        "authorization": {
            "decision": "ALLOW", "scope": "eval", "expires_at": "2099-01-01T00:00:00Z"
        },
        "models": models,
        "scorer": "verbatim",
        "template": "chat",
        "decoding": "greedy",
    }
    monkeypatch.setattr(sys, "argv", ["eval", "--config", str(config), "--out", str(out)])
    monkeypatch.setattr(wave, "PROBES", wave.PROBES[:1])
    manifest["recipe_sha256"] = _recipe(wave)
    config.write_text(json.dumps(manifest), encoding="utf-8")
    # Exercise real admission and JSON persistence with no environment or model access.
    monkeypatch.setattr(wave, "os", MagicMock())
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    stack = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", stack)

    def fake_tokenizer(repo, *, revision, **kwargs):
        if skip_second and revision == SECOND:
            raise ValueError("Should have a `model_type` key in its config.json")
        tokenizer = MagicMock(chat_template="chat", pad_token_id=0)
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.return_value.__contains__.return_value = True
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 1))}
        tokenizer.decode.return_value = revision
        return tokenizer

    stack.AutoTokenizer.from_pretrained.side_effect = fake_tokenizer
    wave.main()
    receipt = json.loads(out.read_bytes())
    assert receipt["schema"] == "szl.model-eval/v1"
    assert receipt["model_pins"] == [{"kind": "hub", **model} for model in models]
    results = receipt["models"]
    assert set(results) == {f"{REPO}@{FIRST}", f"{REPO}@{SECOND}"}
    assert results[f"{REPO}@{FIRST}"][0]["output"] == FIRST
    second = results[f"{REPO}@{SECOND}"][0]
    if skip_second:
        assert second["kind"] == "skip"
    else:
        assert second["output"] == SECOND
    loads = stack.AutoModelForCausalLM.from_pretrained.call_args_list
    assert [(call.args[0], call.kwargs["revision"]) for call in loads] == [
        (REPO, rev) for rev in ([FIRST] if skip_second else [FIRST, SECOND])
    ]


def test_mixed_wave_preserves_unique_ids_and_local_paths():
    pins = [
        {"kind": "hub", "id": REPO, "revision": SECOND},
        {"kind": "local", "path": "/models/local", "sha256": "d" * 64},
        {"kind": "hub", "id": "org/other", "revision": FIRST},
        {"kind": "hub", "id": REPO, "revision": FIRST},
    ]
    assert _load_wave()._result_keys(pins) == [
        f"{REPO}@{SECOND}", "/models/local", "org/other", f"{REPO}@{FIRST}"
    ]


def test_ambiguous_result_key_fails_closed(capsys):
    pins = [
        {"kind": "hub", "id": REPO, "revision": FIRST},
        {"kind": "hub", "id": REPO, "revision": SECOND},
        {"kind": "local", "path": f"{REPO}@{FIRST}", "sha256": "d" * 64},
    ]
    with pytest.raises(SystemExit, match="1"):
        _load_wave()._result_keys(pins)
    assert "EVAL_RESULT_KEY_COLLISION" in capsys.readouterr().err
