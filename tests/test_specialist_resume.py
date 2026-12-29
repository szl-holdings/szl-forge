# SPDX-License-Identifier: Apache-2.0
"""Exercise each real SFT dispatcher and callback with synthetic, offline peers."""
import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training import train_wave as wave


@pytest.fixture(params=["nemotron", "qwen35"])
def worker(request, tmp_path, monkeypatch):
    family = request.param
    module = getattr(wave, f"_{family}_wave")()
    monkeypatch.setattr(wave, f"_{family}_wave", lambda: module)
    trainer = Mock()
    trainer.state.global_step = 17
    build = Mock(return_value=(trainer, {"rows": 12, "lora_targets": ["fixture"]}))
    monkeypatch.setattr(module, f"build_{family}_trainer", build)
    base = {"id": "fixture/model", "revision": "a" * 40}
    compat = Mock()
    compat.nemotron_base.return_value = base if family == "nemotron" else None
    compat.qwen35_base.return_value = base if family == "qwen35" else None
    compat.architecture_family.return_value = "qwen3_5"
    compat.precision_kwargs.return_value = {"bf16": True, "fp16": False}
    compat.reasoning_settings.return_value = {"enable_thinking": False}
    monkeypatch.setattr(wave, "_compat", lambda: compat)
    monkeypatch.setenv("HF_TOKEN", "offline-fixture")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), bfloat16=object()))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=Mock(), AutoTokenizer=Mock(), BitsAndBytesConfig=Mock(),
        TrainerCallback=object))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: SimpleNamespace(column_names=[])))
    out = tmp_path / "specialist"
    config = {"out": str(out), "method": "lora16", "student": base,
              "resume_from_checkpoint": "best-effort", "save_total_limit": 7,
              "save_steps": 17, "save_strategy": "steps"}
    decision = dict(ok=True, config=config, accepted_examples=12, train_jsonl="synthetic",
                    student_id=base["id"], student_revision=base["revision"],
                    dataset_id="fixture/train", dataset_revision="b"*40,
                    corpus_sha256="c"*64, holdout_sha256="d"*64)
    contract = SimpleNamespace(MIN_ACCEPTED_EXAMPLES=12, SCHEMA="fixture",
                               evaluate_path=lambda *args, **kwargs: decision)
    monkeypatch.setattr(wave, "_contract", lambda: contract)
    return SimpleNamespace(run=lambda: wave._train_after_gates(decision, tmp_path / "cfg"),
                           trainer=trainer, config=config, out=out, module=module,
                           family=family, receipt=compat.finalize_training_receipt)


def checkpoint(worker):
    path = worker.out / "checkpoint-17"
    path.mkdir(parents=True)
    (path / "trainer_state.json").write_text('{"global_step": 17}')
    (path / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (path / name).write_bytes(b"synthetic fixture")
    return path


def test_specialist_roundtrip(worker):
    worker.run()
    worker.trainer.train.assert_called_once_with(resume_from_checkpoint=None)
    assert worker.receipt.call_args.args[1]["resumed_from"] is None
    path = checkpoint(worker)
    callback = worker.trainer.add_callback.call_args.args[0]
    callback.on_save(SimpleNamespace(output_dir=str(worker.out)), worker.trainer.state, None)
    worker.trainer.reset_mock()
    worker.run()
    worker.trainer.train.assert_called_once_with(resume_from_checkpoint=str(path))
    receipt = worker.receipt.call_args.args[1]
    assert receipt["resumed_from"] == path.name
    for key in ("resume_from_checkpoint", "save_steps", "save_strategy", "save_total_limit"):
        assert receipt[key] == worker.config[key]


@pytest.mark.parametrize("mode", [True, "best-effort"])
@pytest.mark.parametrize("reason", ["JOB", "RECIPE", "BYTES"])
def test_specialist_refuses_mismatched_checkpoint(worker, mode, reason, capsys):
    worker.config["resume_from_checkpoint"] = mode
    path = checkpoint(worker)
    saved = dict(worker.config, student={"id": "other/model"}) if reason == "RECIPE" else worker.config
    digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
    wave._checkpoint_manifests().commit_manifest(path, {
        "step": 17, "job_id": "other" if reason == "JOB" else worker.out.name,
        "recipe_sha256": digest})
    if reason == "BYTES":
        (path / "optimizer.pt").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        worker.run()
    assert f"CHECKPOINT_{reason}_MISMATCH" in capsys.readouterr().err
    worker.trainer.train.assert_not_called()
    worker.receipt.assert_not_called()


def test_specialist_strict_missing_checkpoint(worker, capsys):
    worker.config["resume_from_checkpoint"] = True
    with pytest.raises(SystemExit):
        worker.run()
    assert "NO_CHECKPOINT" in capsys.readouterr().err
    worker.trainer.train.assert_not_called()
    worker.receipt.assert_not_called()


def test_specialist_save_limit(worker):
    constructor = getattr(worker.module, f"{worker.family}_sft_config")
    settings = constructor(dict, wave._hyperparameters(worker.config), str(worker.out), {})
    assert settings["save_total_limit"] == 7
