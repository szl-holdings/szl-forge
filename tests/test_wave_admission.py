# SPDX-License-Identifier: Apache-2.0
"""FORGE-01: DPO and eval admission stops before model import, credentials, or writes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ADMISSION = load("szl_wave_admission_test", "training/wave_admission.py")


HOLDOUT = b'{"prompt": "held out"}\n'


def dpo_doc(**over):
    doc = {
        "schema": "szl.forge.wave-admission/v1",
        "kind": "dpo",
        "rights": "ADMITTED_FOR_TRAINING",
        "recipe_sha256": "a" * 64,
        "model": {"id": "ExampleOrg/student", "revision": "b" * 40},
        "dataset": {"id": "ExampleOrg/data", "revision": "c" * 40},
        "train_sha256": "d" * 64,
        "holdout_sha256": hashlib.sha256(HOLDOUT).hexdigest(),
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
        ({"tokenizer": {"id": "ExampleOrg/tok", "revision": "b" * 40}}, "ADMISSION_TOKENIZER_PIN_UNSUPPORTED"),
        ({"authorization": {"decision": "ALLOW", "scope": "dpo", "expires_at": "2099-01-01T00:00:00Z", "revoked": "true"}}, "ADMISSION_AUTHORIZATION_REVOKED"),
        ({"authorization": {"decision": "ALLOW", "scope": "dpo", "expires_at": "2099-01-01T00:00:00Z", "revoked": False, "self_authorized": "yes"}}, "ADMISSION_SELF_AUTHORIZED"),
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
    artifact = tmp_path / "pairs.jsonl"
    artifact.write_bytes(b"rows")
    doc = dpo_doc(dataset={"path": "pairs.jsonl", "sha256": "0" * 64})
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


def test_duplicate_manifest_keys_are_rejected(tmp_path, monkeypatch, capsys):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(dpo_doc()).replace("{", '{"rights": "REVOKED",', 1))
    decision = ADMISSION.evaluate_path(path, expected_kind="dpo")
    assert decision["codes"] == ["ADMISSION_CONFIG_UNREADABLE"]
    monkeypatch.setattr(sys, "argv", ["wave", "--config", str(path), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        load("dpo_duplicate", "training/dpo_wave.py").main()
    assert "ADMISSION_CONFIG_UNREADABLE" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["scorer", "template", "decoding"])
def test_eval_refuses_a_contract_it_does_not_implement(tmp_path, field):
    decision = ADMISSION.evaluate(eval_doc(**{field: "other"}), config_dir=tmp_path, expected_kind="eval")
    assert decision["codes"] == ["ADMISSION_EVAL_CONTRACT_UNSUPPORTED"]


def pairs(count):
    return [{"prompt": f"p{i}", "chosen": "yes", "rejected": "no"} for i in range(count)]


def test_preference_rows_are_checked():
    floor = 32
    assert ADMISSION.preference_problem(pairs(floor)) is None
    assert ADMISSION.preference_problem(pairs(floor - 1)).startswith("PREFERENCE_FLOOR")
    assert ADMISSION.preference_problem([]).startswith("PREFERENCE_FLOOR")
    assert "DUPLICATE" in ADMISSION.preference_problem(pairs(floor) + pairs(1))
    same = {"prompt": "p", "chosen": "x", "rejected": "x"}
    assert "NOT_A_PREFERENCE" in ADMISSION.preference_problem([same])
    assert "ROW_INVALID" in ADMISSION.preference_problem([{"prompt": "p", "chosen": "x"}])
    assert "NOT_A_PREFERENCE" in ADMISSION.preference_problem([{**same, "rejected": "x  "}])
    spaced = [{"prompt": "p" + " " * i, "chosen": "yes", "rejected": "no"} for i in range(floor)]
    assert "DUPLICATE" in ADMISSION.preference_problem(spaced)
    chat = [{"role": "user", "content": "hello"}]
    assert "FLOOR" in ADMISSION.preference_problem([{"prompt": chat, "chosen": "x", "rejected": "y"}])
    text = {"prompt": '[["user", "hello"]]', "chosen": "x", "rejected": "y"}
    assert "FLOOR" in ADMISSION.preference_problem([text, {**text, "prompt": chat}])
    for bad in (1, True, "  ", [], ["text"], [{"role": "user", "content": " "}]):
        assert "ROW_INVALID" in ADMISSION.preference_problem([{**same, "prompt": bad}])


class Stack:
    """A model stack that records loads and trains nothing."""

    def __init__(self, monkeypatch, fail_generation=False, output="UNAVAILABLE", adapter=None, bad=()):
        self.peft = types.SimpleNamespace(base_model_name_or_path="/cache/path", revision=None)
        self.trained, self.generation, self.root = None, [], None
        self.loads, self.fail = [], fail_generation
        stack = self

        class Tokens(dict):
            def to(self, device):
                return self

        class Tokenizer:
            chat_template, pad_token_id, eos_token, eos_token_id = "chat", 0, "<e>", 1

            def apply_chat_template(self, *args, **kwargs):
                return "rendered"

            def __call__(self, *args, **kwargs):
                return Tokens(input_ids=types.SimpleNamespace(shape=(1, 2)))

            def decode(self, *args, **kwargs):
                return output

            def save_pretrained(self, out):
                pass

        class GenerationConfig:
            num_beams = 1

            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Model:
            peft_config = {"default": self.peft}

            def __init__(self):
                self.generation_config = GenerationConfig(num_beams=4, bos_token_id=0, eos_token_id=[1, 2])

            def generate(self, **kwargs):
                stack.generation.append(self.generation_config)
                if stack.fail:
                    raise RuntimeError("no output")
                return [[1, 2, 3]]

        class Loader:
            @staticmethod
            def from_pretrained(name=None, **kwargs):
                stack.loads.append((name or kwargs["model_name"], kwargs))
                if name in bad:
                    raise RuntimeError("cannot load")
                return (Model(), Tokenizer()) if name is None else Model()

            @staticmethod
            def get_peft_model(model, **kwargs):
                return model

        class TokenizerLoader:
            @staticmethod
            def from_pretrained(name, **kwargs):
                return Tokenizer()

        class Trainer:
            state = types.SimpleNamespace(global_step=4)

            def __init__(self, **kwargs):
                stack.trained = kwargs

            def train(self):
                return types.SimpleNamespace(training_loss=0.5)

            def save_model(self, out):
                pass

        class Dataset:
            @staticmethod
            def from_list(rows):
                return list(rows)

        def snapshot_download(repo_id, revision, **kwargs):
            path = Path(tempfile.mkdtemp()) / (self.root or revision)
            path.mkdir()
            if adapter:
                (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": adapter, "revision": "f" * 40}))
            return str(path)

        modules = {
            "huggingface_hub": {"snapshot_download": snapshot_download},
            "torch": {
                "cuda": types.SimpleNamespace(
                    is_available=lambda: True, is_bf16_supported=lambda: True, empty_cache=lambda: None
                ),
                "bfloat16": "bf16", "float16": "f16", "float32": "f32",
            },
            "unsloth": {"FastLanguageModel": Loader},
            "datasets": {"Dataset": Dataset},
            "trl": {"DPOTrainer": Trainer, "DPOConfig": dict},
            "transformers": {"AutoTokenizer": TokenizerLoader, "AutoModelForCausalLM": Loader, "GenerationConfig": GenerationConfig},
        }
        for name, attrs in modules.items():
            module = types.ModuleType(name)
            module.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setenv("HF_TOKEN", "test-not-a-real-token")


def run(wave, doc, tmp_path, monkeypatch, *flags, out="out"):
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps(doc))
    argv = ["wave", "--config", str(config), "--out", str(tmp_path / out), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        wave.main()
    except SystemExit as exc:
        return exc.code
    return 0


def dpo_wave_doc(tmp_path, rows, **over):
    """A manifest with the corpus files and operator receipt the DPO wave opens."""
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (tmp_path / "pairs.jsonl").write_bytes(raw)
    (tmp_path / "holdout.jsonl").write_bytes(HOLDOUT)
    doc = dpo_doc(
        dataset={"id": "ExampleOrg/data", "revision": "c" * 40, "split": "train"},
        train_jsonl="pairs.jsonl", holdout_jsonl="holdout.jsonl", admission="operator.json",
        train_sha256=hashlib.sha256(raw).hexdigest(), **over,
    )
    (tmp_path / "operator.json").write_text(json.dumps({
        "schema": "szl.forge.training-admission/v1",
        "rights": "ADMITTED_FOR_TRAINING",
        "commercial_use": "ADMITTED",
        "basis": "OPERATOR_ADMISSION_RECEIPT",
        "license": "Synthetic-only",
        "dataset_id": "ExampleOrg/data",
        "revision": "c" * 40,
        "split": "train",
        "corpus_sha256": doc["train_sha256"],
        "holdout_sha256": doc["holdout_sha256"],
    }))
    return doc


def dpo_recipe(dpo, monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["wave", "--config", "c", "--out", "o", *flags])
    return ADMISSION.recipe_digest("dpo", dpo.recipe_settings(dpo.parse_args()))


def test_dpo_runs_only_the_admitted_recipe_and_records_it(tmp_path, monkeypatch, capsys):
    dpo = load("dpo_recipe", "training/dpo_wave.py")
    stack = Stack(monkeypatch)
    doc = dpo_wave_doc(tmp_path, pairs(32), recipe_sha256=dpo_recipe(dpo, monkeypatch))
    assert run(dpo, doc, tmp_path, monkeypatch, "--lr", "0.5") == 1
    assert "DPO_RECIPE_MISMATCH" in capsys.readouterr().err
    assert stack.loads == []

    assert run(dpo, doc, tmp_path, monkeypatch) == 0
    [(name, kwargs)] = stack.loads
    assert Path(name).name == doc["model"]["revision"] and kwargs["use_exact_model_name"] is True
    assert (stack.peft.base_model_name_or_path, stack.peft.revision) == tuple(doc["model"].values())
    receipt = json.loads((tmp_path / "out" / "train-receipt.json").read_text())
    assert receipt["recipe_sha256"] == doc["recipe_sha256"]
    assert receipt["holdout_sha256"] == doc["holdout_sha256"]
    assert receipt["corpus_sha256"] == doc["train_sha256"]
    assert receipt["admission_config_sha256"] == hashlib.sha256((tmp_path / "cfg.json").read_bytes()).hexdigest()
    assert stack.trained["train_dataset"] == pairs(32)
    assert "max_prompt_length" not in stack.trained["args"]
    assert receipt["preference_pairs"] == 32
    assert receipt["adapter_base"] is None
    assert receipt["lora"] == dpo.LORA and receipt["load_in_4bit"] is True
    monkeypatch.setitem(dpo.LORA, "r", 64)
    assert dpo_recipe(dpo, monkeypatch) != doc["recipe_sha256"]


def test_dpo_names_an_unpinned_adapter_base_and_refuses_a_wrong_snapshot(tmp_path, monkeypatch):
    dpo = load("dpo_adapter", "training/dpo_wave.py")
    stack = Stack(monkeypatch, adapter="Org/base")
    doc = dpo_wave_doc(tmp_path, pairs(32), recipe_sha256=dpo_recipe(dpo, monkeypatch))
    assert run(dpo, doc, tmp_path, monkeypatch) == 0
    receipt = json.loads((tmp_path / "out" / "train-receipt.json").read_text())
    assert receipt["adapter_base"] == {
        "id": "Org/base", "declared_revision": "f" * 40, "revision_status": "UNPINNED_DEFAULT_BRANCH",
    }
    assert stack.peft.revision is None
    # TRL 0.23.1 has the option and defaults it to 512, so it must be switched off.
    config = type("DPOConfig", (dict,), {"__dataclass_fields__": {"max_prompt_length": None}})
    monkeypatch.setattr(sys.modules["trl"], "DPOConfig", config)
    assert run(dpo, doc, tmp_path, monkeypatch, out="older-trl") == 0
    assert stack.trained["args"]["max_prompt_length"] is None
    stack.root = "main"
    with pytest.raises(RuntimeError, match="is not revision"):
        run(dpo, doc, tmp_path, monkeypatch, out="again")


def test_local_model_pins_are_refused(tmp_path):
    pin = {"path": "holdout.jsonl", "sha256": hashlib.sha256(HOLDOUT).hexdigest()}
    for kind, doc in (("dpo", dpo_doc(model=pin)), ("eval", eval_doc(models=[pin]))):
        decision = ADMISSION.evaluate(doc, config_dir=tmp_path, expected_kind=kind)
        assert "ADMISSION_LOCAL_MODEL_UNSUPPORTED" in decision["codes"]


def test_eval_resets_generation_defaults_and_keeps_stop_tokens(tmp_path, monkeypatch):
    wave = load("eval_greedy", "training/eval_wave.py")
    stack = Stack(monkeypatch)
    assert run(wave, eval_doc(recipe_sha256=eval_recipe(wave)), tmp_path, monkeypatch) == 0
    assert {config.num_beams for config in stack.generation} == {1}
    assert stack.generation[0].eos_token_id == [1, 2]


def test_eval_with_only_blank_output_is_not_a_success(tmp_path, monkeypatch, capsys):
    wave = load("eval_blank", "training/eval_wave.py")
    Stack(monkeypatch, output=" ")
    assert run(wave, eval_doc(recipe_sha256=eval_recipe(wave)), tmp_path, monkeypatch) == 1
    assert "MODEL_SILENT" in capsys.readouterr().err


def test_eval_load_failure_keeps_the_other_results(tmp_path, monkeypatch, capsys):
    wave = load("eval_load", "training/eval_wave.py")
    Stack(monkeypatch, bad=("org/bad",))
    models = [{"id": f"org/{name}", "revision": "b" * 40} for name in ("good", "bad")]
    assert run(wave, eval_doc(models=models, recipe_sha256=eval_recipe(wave)), tmp_path, monkeypatch) == 1
    assert "MODEL_LOAD_FAILED: 1" in capsys.readouterr().err
    results = json.loads((tmp_path / "out").read_text())["models"]
    assert len(results["org/good"]) == len(wave.PROBES)
    assert results["org/bad"][0]["output"] == "LOAD_ERROR: RuntimeError"


def test_dpo_bad_rows_stop_before_the_model_loads(tmp_path, monkeypatch, capsys):
    dpo = load("dpo_rows", "training/dpo_wave.py")
    stack = Stack(monkeypatch)
    doc = dpo_wave_doc(tmp_path, pairs(31), recipe_sha256=dpo_recipe(dpo, monkeypatch))
    assert run(dpo, doc, tmp_path, monkeypatch) == 1
    assert "PREFERENCE_FLOOR" in capsys.readouterr().err
    assert stack.loads == []


def eval_recipe(wave, tokens=200):
    return ADMISSION.recipe_digest("eval", {"max_new_tokens": tokens, "probes": wave.PROBES})


def test_eval_keeps_each_revision_and_binds_its_settings(tmp_path, monkeypatch, capsys):
    wave = load("eval_revisions", "training/eval_wave.py")
    stack = Stack(monkeypatch)
    models = [{"id": "org/test", "revision": c * 40} for c in "bc"]
    doc = eval_doc(models=models, recipe_sha256=eval_recipe(wave))
    assert run(wave, doc, tmp_path, monkeypatch, "--max-new-tokens", "5") == 1
    assert "EVAL_RECIPE_MISMATCH" in capsys.readouterr().err
    assert stack.loads == []
    assert run(wave, doc, tmp_path, monkeypatch) == 0
    receipt = json.loads((tmp_path / "out").read_text())
    assert set(receipt["models"]) == {f"org/test@{c * 40}" for c in "bc"}
    assert receipt["decoding"] == "greedy"
    assert receipt["recipe_sha256"] == doc["recipe_sha256"]


def test_eval_with_failed_generations_is_recorded_but_not_a_success(tmp_path, monkeypatch, capsys):
    wave = load("eval_failed", "training/eval_wave.py")
    Stack(monkeypatch, fail_generation=True)
    assert run(wave, eval_doc(recipe_sha256=eval_recipe(wave)), tmp_path, monkeypatch) == 1
    assert "GENERATION_FAILED" in capsys.readouterr().err
    receipt = json.loads((tmp_path / "out").read_text())
    assert receipt["generation_failures"] == len(wave.PROBES)
