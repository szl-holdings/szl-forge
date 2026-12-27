"""Single-GPU DPO preference pass for SZL Forge models (Unsloth backend).

Runs on one A6000-class GPU after an SFT wave. Loads a preference dataset
with `prompt` / `chosen` / `rejected` fields and applies Direct Preference
Optimization on top of an SFT model pinned by Hub id and revision. Fails closed
on any missing prerequisite; writes a train receipt like the SFT wave.

Usage:
  python dpo_wave.py --config dpo.json --out ./out/dpo

In addition to wave admission, pin dataset.id, dataset.revision and
dataset.split=train. Provide train_jsonl, holdout_jsonl and admission paths
relative to the manifest, plus train_sha256 and holdout_sha256. The operator
receipt uses szl.forge.training-admission/v1. Holdout rows use prompt or
messages. Use text pairs with text prompts, or assistant-only completions
with chat prompts. Only the verified local preference snapshot is consumed.
recipe_sha256 must match the settings the wave will run with; a mismatch prints
the digest of the settings given.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

# Fixed training choices. They are part of the recipe digest and the receipt.
LORA = {
    "r": 16,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "bias": "none",
}
LOAD_IN_4BIT = True
# --seqlen is the only length limit, and the start of an over-long pair is cut.
# TRL 0.23.1 also cuts prompts to 512 tokens by default; TRL 1.x has no such option.
TRUNCATION = {"max_prompt_length": None, "truncation_mode": "keep_end"}


def fail_closed(message: str) -> None:
    print(f"FAIL-CLOSED: {message}", file=sys.stderr)
    raise SystemExit(1)


def _sibling(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"szl_{name}", path)
    if spec is None or spec.loader is None:
        fail_closed(f"DPO_MODULE_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="DPO admission manifest (szl.forge.wave-admission/v1); bare --model/--dataset is not a launch path",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta (KL penalty)")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Direct publication is disabled; omit for local training",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def recipe_settings(args: argparse.Namespace) -> dict:
    return {
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "seqlen": args.seqlen,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_samples": args.max_samples,
        "seed": args.seed,
        "lora": LORA,
        "load_in_4bit": LOAD_IN_4BIT,
        **TRUNCATION,
    }


def _prompt_key(row: dict, validator, code: str) -> str:
    # Treat a plain prompt like a single user turn. Ignore assistant labels
    # exactly as the SFT validator does, including for unlabelled references.
    if not isinstance(row, dict) or ("prompt" in row) == ("messages" in row):
        fail_closed(f"DPO_ADMISSION_REJECTED: {code}")
    messages = row.get("prompt", row.get("messages"))
    if isinstance(messages, str) and "prompt" in row:
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list) or not messages:
        fail_closed(f"DPO_ADMISSION_REJECTED: {code}")
    if not all(
        isinstance(turn, dict)
        and turn.get("role") in validator.ALLOWED_ROLES
        and isinstance(turn.get("content"), str)
        and turn["content"].strip()
        for turn in messages
    ) or not any(turn["role"] == "user" for turn in messages):
        fail_closed(f"DPO_ADMISSION_REJECTED: {code}")
    return validator._fingerprint(messages, inputs_only=True)


def _valid_completion(value, *, chat: bool) -> bool:
    # Every system/user turn must be part of the fingerprinted prompt.
    if not chat:
        return isinstance(value, str) and bool(value.strip())
    return isinstance(value, list) and bool(value) and all(
        isinstance(turn, dict)
        and turn.get("role") == "assistant"
        and isinstance(turn.get("content"), str)
        and turn["content"].strip()
        for turn in value
    )


def _checked_rows(path: Path | None, digest: str, validator, *, training: bool):
    code = "DPO_CORPUS_INVALID" if training else "DPO_HOLDOUT_INVALID"
    try:
        if path is None or path.is_symlink() or not path.is_file():
            fail_closed(f"DPO_ADMISSION_REJECTED: {code}")
        # Hash and parse the same stream. The caller exhausts both iterators
        # before returning any rows to the launcher.
        hasher = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for line in stream:
                hasher.update(line)
                if not line.strip():
                    continue
                row = json.loads(line.decode("utf-8"))
                key = _prompt_key(row, validator, code)
                count += 1
                yield key, row
        if hasher.hexdigest() != digest:
            fail_closed("DPO_ADMISSION_REJECTED: ADMISSION_HASH_MISMATCH")
        if not count:
            fail_closed(f"DPO_ADMISSION_REJECTED: {code}")
    except (OSError, ValueError, RecursionError):
        fail_closed(f"DPO_ADMISSION_REJECTED: {code}")


def _admit_corpus(config: dict, directory: Path) -> list[dict]:
    """Bind both snapshots to the SFT operator policy and retain only train rows."""
    policy = _sibling("launch_contract")
    dataset = config["dataset"]
    ident, revision, codes, _ = policy._pin(dataset, "dataset")
    listed, list_codes, _ = policy._dataset_ids(config)
    denied, _ = policy._deny_ids([ident, *listed])
    codes.extend(list_codes)
    codes.extend(denied)
    if listed and listed != [ident]:
        codes.append("LAUNCH_CONFIG_INVALID")
    if dataset.get("split") != "train":
        codes.append("LAUNCH_SPLIT_NOT_TRAIN")

    train = config.get("train_sha256")
    holdout = config["holdout_sha256"]
    if not isinstance(train, str) or not re.fullmatch(r"[0-9a-f]{64}", train):
        codes.append("ADMISSION_TRAIN_PIN_MISSING")
    train_path = policy._as_path(directory, config.get("train_jsonl"))
    holdout_path = policy._as_path(directory, config.get("holdout_jsonl"))
    if "path" in dataset and (
        policy._as_path(directory, dataset["path"]) != train_path
        or dataset.get("sha256") != train
    ):
        codes.append("LAUNCH_ADMISSION_MISMATCH")
    receipt = policy._as_path(directory, config.get("admission"))
    receipt_codes, _ = policy._check_admission(
        receipt, dataset_id=ident, revision=revision, corpus_sha256=train, holdout_sha256=holdout,
    )
    codes.extend(receipt_codes)
    if codes:
        message = "DPO_ADMISSION_REJECTED: " + ",".join(codes)
        if "LAUNCH_ADMISSION_MISSING" in codes:
            message += ". Supply an operator receipt via admission. HF_TOKEN grants no corpus rights."
        fail_closed(message)

    validator = policy._validator()
    held = {
        key for key, _ in _checked_rows(holdout_path, holdout, validator, training=False)
    }
    rows = []
    for key, row in _checked_rows(train_path, train, validator, training=True):
        if key in held:
            fail_closed("DPO_ADMISSION_REJECTED: LAUNCH_HOLDOUT_OVERLAP")
        chat = isinstance(row.get("prompt"), list)
        if "prompt" not in row or not all(
            _valid_completion(row.get(field), chat=chat) for field in ("chosen", "rejected")
        ):
            fail_closed("DPO_ADMISSION_REJECTED: DPO_CORPUS_INVALID")
        if rows and chat != isinstance(rows[0]["prompt"], list):
            fail_closed("DPO_ADMISSION_REJECTED: DPO_CORPUS_INVALID")
        rows.append({field: row[field] for field in config["preference_fields"]})
    return rows


def main() -> None:
    args = parse_args()
    # Evaluate both gates on the same manifest, even if the path is replaced.
    admission = _sibling("wave_admission")
    try:
        raw = args.config.read_bytes()
        config = json.loads(raw.decode("utf-8"), object_pairs_hook=admission._unique)
    except (OSError, ValueError, RecursionError):
        fail_closed("DPO_ADMISSION_REJECTED: ADMISSION_CONFIG_UNREADABLE")
    decision = admission.evaluate(
        config, config_dir=args.config.parent, expected_kind="dpo",
    )
    if not decision["ok"]:
        fail_closed("DPO_ADMISSION_REJECTED: " + ",".join(decision["codes"]))

    if args.repo_id:
        fail_closed(
            "DIRECT_HUB_PUBLISH_DISABLED: omit --repo-id for local training; "
            "export artifacts and use .github/workflows/model-publish-gate.yml"
        )
    compat = _sibling("trainer_compat")
    compat.require_unused_receipt(Path(args.out) / "train-receipt.json")
    rows = _admit_corpus(config, args.config.parent)
    if args.max_samples is not None:
        rows = rows[: max(args.max_samples, 0)]
    problem = admission.preference_problem(rows)
    if problem is not None:
        fail_closed(problem)
    recipe = admission.recipe_digest("dpo", recipe_settings(args))
    if recipe != decision["recipe_sha256"]:
        fail_closed(
            "DPO_RECIPE_MISMATCH: the command-line settings are not the admitted "
            f"recipe; these settings have recipe_sha256 {recipe}"
        )
    if not os.environ.get("HF_TOKEN"):
        fail_closed(
            "HF_TOKEN is not set; authenticated model and dataset access require it."
        )

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        fail_closed("unsloth is not installed. pip install unsloth")

    import torch

    if not torch.cuda.is_available():
        fail_closed("CUDA is not available; this trainer requires one GPU.")

    load = compat.unsloth_load_kwargs(torch, load_in_4bit=LOAD_IN_4BIT)
    model_pin = decision["model"]
    snapshot = compat.pinned_snapshot(model_pin["id"], model_pin["revision"])
    adapter_base = compat.adapter_base(snapshot)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=snapshot,
        max_seq_length=args.seqlen,
        # Unsloth otherwise maps known ids to its own pre-quantized repositories.
        use_exact_model_name=True,
        dtype=load["dtype"],
        load_in_4bit=load["load_in_4bit"],
    )
    try:
        compat.require_padding_token(tokenizer)
    except RuntimeError as exc:
        fail_closed(f"TOKENIZER: {exc}")

    model = FastLanguageModel.get_peft_model(
        model,
        **LORA,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    if adapter_base is None:
        compat.name_adapter_base(model, model_pin["id"], model_pin["revision"])

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    # Do not reopen a mutable path or fetch another split after admission.
    data = Dataset.from_list(rows)
    del rows
    sample = data[0]
    if isinstance(sample.get("prompt"), list):
        try:
            compat.require_chat_template(tokenizer)
        except RuntimeError as exc:
            fail_closed(f"CHAT_TEMPLATE: {exc}")
    print(f"preference pairs: {len(data)}")

    truncation = dict(TRUNCATION)
    if "max_prompt_length" not in getattr(DPOConfig, "__dataclass_fields__", {}):
        del truncation["max_prompt_length"]
    trainer = DPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data,
        args=DPOConfig(
            output_dir=str(args.out),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=args.beta,
            logging_steps=10,
            save_steps=100,
            save_total_limit=2,
            **compat.precision_kwargs(torch),
            max_length=args.seqlen,
            **truncation,
            seed=args.seed,
            report_to=[],
        ),
    )

    print("DPO start")
    train_output = trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    receipt = {
        "model": decision["model"],
        "dataset": decision["dataset"],
        "dataset_id": config["dataset"]["id"],
        "dataset_revision": config["dataset"]["revision"],
        "corpus_sha256": config["train_sha256"],
        "holdout_sha256": config["holdout_sha256"],
        "admission_schema": decision["schema"],
        "admission_config_sha256": hashlib.sha256(raw).hexdigest(),
        "recipe_sha256": recipe,
        "adapter_base": adapter_base,
        "preference_pairs": len(data),
        "stage": "DPO",
        **recipe_settings(args),
        "steps": int(trainer.state.global_step),
    }
    receipt_path = Path(args.out) / "train-receipt.json"
    digest = compat.finalize_training_receipt(receipt_path, receipt, train_output)
    print(f"receipt written: {receipt_path} sha256={digest}")

    if args.repo_id:
        fail_closed(
            "DIRECT_HUB_PUBLISH_DISABLED: export artifacts and use "
            ".github/workflows/model-publish-gate.yml"
        )

    print("DPO wave complete")


if __name__ == "__main__":
    main()
