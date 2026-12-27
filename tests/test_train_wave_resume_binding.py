# SPDX-License-Identifier: Apache-2.0
"""SFT resume must match the saving job and recipe, even in best-effort mode."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("train_wave_resume", ROOT / "training/train_wave.py")
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object))
    return Mock(args=SimpleNamespace(bf16=True, fp16=False))


def prepare(trainer, config):
    return TRAIN._prepare_resume(trainer, {"config": config}, TRAIN._hyperparameters(config))


def recipe_digest(config):
    effective = {**TRAIN._hyperparameters(config), "bf16": True, "fp16": False}
    return TRAIN._checkpoint_manifests().resume_identity({"config": config}, effective)


def checkpoint(out):
    path = out / "checkpoint-10"
    path.mkdir(parents=True)
    (path / "trainer_state.json").write_text('{"global_step": 10}', encoding="utf-8")
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (path / name).write_bytes(b"fixture")
    return path


def test_save_and_resume_use_the_existing_manifest_contract(tmp_path, trainer):
    out = tmp_path / "wave-a"
    config = {"seed": 42, "out": str(out), "resume_from_checkpoint": "best-effort"}
    assert prepare(trainer, config) is None

    path = checkpoint(out)
    callback = trainer.add_callback.call_args.args[0]
    callback.on_save(
        SimpleNamespace(output_dir=str(out), fp16=False), SimpleNamespace(global_step=10), None
    )
    manifest = json.loads((path / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    assert manifest["job_id"] == "wave-a"
    assert manifest["recipe_sha256"] == recipe_digest(config)

    reordered = dict(reversed(config.items()))
    assert prepare(trainer, reordered) == path


@pytest.mark.parametrize("mode", [True, "best-effort"])
@pytest.mark.parametrize("mismatch", ["JOB", "RECIPE"])
def test_valid_checkpoint_for_other_identity_is_rejected(tmp_path, trainer, capsys, mode, mismatch):
    out = tmp_path / "wave-a"
    config = {"out": str(out), "seed": 42, "resume_from_checkpoint": mode}
    saved_config = dict(config, seed=43) if mismatch == "RECIPE" else config
    path = checkpoint(out)
    manifests = TRAIN._checkpoint_manifests()
    manifests.commit_manifest(
        path,
        {
            "step": 10,
            "job_id": "wave-b" if mismatch == "JOB" else out.name,
            "recipe_sha256": recipe_digest(saved_config),
        },
    )
    # Integrity alone passes. Only the active launch identity should reject it.
    assert manifests.select_verified_resume(out) == (path, "VERIFIED")
    with pytest.raises(SystemExit) as stopped:
        prepare(trainer, config)
    assert stopped.value.code == 1
    error = capsys.readouterr().err
    assert f"RESUME_CHECKPOINT_UNVERIFIED: CHECKPOINT_{mismatch}_MISMATCH" in error
