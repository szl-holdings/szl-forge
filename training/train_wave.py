"""Single-GPU SFT training wave for SZL Forge models (Unsloth backend).

The launch document is ``--config``. ``training/launch_contract.py`` evaluates
rights, immutable student and dataset pins, train-versus-holdout separation,
and the 32-example floor before this process imports a model stack, reads
``HF_TOKEN``, or writes to the Hub. Explicit ``--model`` / ``--datasets``
arguments are not a second launch path.

Usage:
  python train_wave.py --config training/w30/distill-r2.blocked.json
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
from typing import NoReturn


def fail_closed(message: str) -> NoReturn:
    print(f"FAIL-CLOSED: {message}", file=sys.stderr)
    raise SystemExit(1)


_CHECKPOINT_NAME = re.compile(r"^checkpoint-(\d+)$")
_CHECKPOINT_WEIGHTS = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
)


def _checkpoint_step(path: Path) -> int | None:
    match = _CHECKPOINT_NAME.match(path.name)
    return int(match.group(1)) if match else None


def _checkpoint_usable(path: Path) -> bool:
    if not path.is_dir():
        return False
    state = path / "trainer_state.json"
    if not state.is_file():
        return False
    try:
        json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return any((path / name).is_file() for name in _CHECKPOINT_WEIGHTS)


def _checkpoint_manifests():
    path = Path(__file__).resolve().parent / "checkpoint_manifest.py"
    spec = importlib.util.spec_from_file_location("szl_checkpoint_manifest", path)
    if spec is None or spec.loader is None:
        fail_closed(f"CHECKPOINT_MANIFEST_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _select_resume_checkpoint(
    out: Path,
    resume_from_checkpoint,
    *,
    job_id: str | None = None,
    recipe_sha256: str | None = None,
) -> Path | None:
    """Resume only from the committed, hash-verified checkpoint pointer.

    The numerically greatest directory name is not a resume identity. A
    best-effort fresh start is allowed only when no checkpoint directory exists.
    """
    if not resume_from_checkpoint:
        return None
    selected, reason = _checkpoint_manifests().select_verified_resume(
        Path(out), job_id=job_id, recipe_sha256=recipe_sha256
    )
    if selected is not None:
        return selected
    if reason == "NO_CHECKPOINT" and resume_from_checkpoint == "best-effort":
        print("resume best-effort: no checkpoint-*; starting a separate fresh run")
        return None
    fail_closed(f"RESUME_CHECKPOINT_UNVERIFIED: {reason}")


def _configure_checkpointing(trainer, args: dict, config: dict) -> Path | None:
    """Use one launch identity for both checkpoint saves and resume verification."""
    from transformers import TrainerCallback

    out = Path(args["out"])
    job_id = out.name
    recipe_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()

    class _CheckpointManifestCallback(TrainerCallback):
        def on_save(self, args_, state, control, **kwargs):
            checkpoint = Path(args_.output_dir) / f"checkpoint-{state.global_step}"
            if checkpoint.is_dir() and not checkpoint.is_symlink():
                _checkpoint_manifests().commit_manifest(
                    checkpoint,
                    {
                        "step": int(state.global_step),
                        "job_id": job_id,
                        "recipe_sha256": recipe_sha256,
                    },
                )
            return control

    trainer.add_callback(_CheckpointManifestCallback())

    return _select_resume_checkpoint(
        out,
        args["resume_from_checkpoint"],
        job_id=job_id,
        recipe_sha256=recipe_sha256,
    )


def _select_resume_checkpoint_by_directory_name(out: Path, resume_from_checkpoint) -> Path | None:
    if not resume_from_checkpoint:
        return None
    usable: list[tuple[int, Path]] = []
    rejected: list[Path] = []
    for path in sorted(Path(out).glob("checkpoint-*")):
        step = _checkpoint_step(path)
        if step is None:
            continue
        if _checkpoint_usable(path):
            usable.append((step, path))
        else:
            rejected.append(path)
    if not usable:
        if resume_from_checkpoint == "best-effort":
            print("resume best-effort: no usable checkpoint-*; starting fresh")
            return None
        detail = ""
        if rejected:
            detail = "; unusable: " + ", ".join(sorted(path.name for path in rejected))
        fail_closed(
            f"RESUME_CHECKPOINT_MISSING: resume_from_checkpoint is strict but no usable "
            f"checkpoint-* exists under {out}{detail}"
        )
    for path in rejected:
        print(f"ignoring unusable checkpoint {path}", file=sys.stderr)
    return max(usable, key=lambda item: item[0])[1]


def _compat():
    path = Path(__file__).resolve().parent / "trainer_compat.py"
    spec = importlib.util.spec_from_file_location("szl_trainer_compat", path)
    if spec is None or spec.loader is None:
        fail_closed(f"TRAINER_COMPAT_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract():
    path = Path(__file__).resolve().parent / "launch_contract.py"
    spec = importlib.util.spec_from_file_location("szl_launch_contract", path)
    if spec is None or spec.loader is None:
        fail_closed(f"LAUNCH_CONFIG_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Wave config evaluated before any launch",
    )
    parser.add_argument(
        "--model", default=None, help="Rejected when it disagrees with the config pin"
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="Rejected when it disagrees with the config pin",
    )
    parser.add_argument("--method", choices=("qlora", "lora16"), default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seqlen", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target cross-check only; set local_only=true in the config to train",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-repo-id", default=None)
    return parser.parse_args(argv)


def _effective_training_values(config: dict) -> dict:
    """Values the trainer will use. CLI flags must match these or be absent."""
    try:
        values = {
            "epochs": float(config.get("epochs", 3.0)),
            "lr": float(config.get("lr", 2e-4)),
            "seqlen": int(config.get("seqlen", 4096)),
            "batch_size": int(config.get("batch_size", 2)),
            "grad_accum": int(config.get("grad_accum", 8)),
            "seed": int(config.get("seed", 3407)),
        }
    except (TypeError, ValueError) as exc:
        fail_closed(f"LAUNCH_CONFIG_INVALID: hyperparameters are not numeric ({exc})")
    pack = config.get("pack", False)
    if not isinstance(pack, bool):
        fail_closed("LAUNCH_CONFIG_INVALID: pack must be a boolean")
    values["pack"] = pack
    steps = config.get("max_steps", -1)
    if type(steps) is not int or (steps != -1 and steps < 1):
        fail_closed("LAUNCH_CONFIG_INVALID: max_steps must be a positive integer when supplied")
    values["max_steps"] = steps
    save_steps = config.get("save_steps", 200)
    if type(save_steps) is not int or save_steps < 1:
        fail_closed(
            "LAUNCH_CONFIG_INVALID: save_steps must be a positive integer when supplied"
        )
    values["save_steps"] = save_steps
    save_total_limit = config.get("save_total_limit", 3)
    if type(save_total_limit) is not int or save_total_limit < 1:
        fail_closed(
            "LAUNCH_CONFIG_INVALID: save_total_limit must be a positive integer when supplied"
        )
    values["save_total_limit"] = save_total_limit
    save_strategy = config.get("save_strategy", "steps")
    if save_strategy not in ("steps", "epoch", "no"):
        fail_closed(
            "LAUNCH_CONFIG_INVALID: save_strategy must be one of steps, epoch, no"
        )
    values["save_strategy"] = save_strategy
    resume_from_checkpoint = config.get("resume_from_checkpoint", False)
    resume_ok = (
        type(resume_from_checkpoint) is bool or resume_from_checkpoint == "best-effort"
    )
    if not resume_ok:
        fail_closed(
            "LAUNCH_CONFIG_INVALID: resume_from_checkpoint must be false, true, or best-effort"
        )
    values["resume_from_checkpoint"] = resume_from_checkpoint
    return values


def _hyperparameters(config: dict) -> dict:
    values = _effective_training_values(config)
    local_only = config.get("local_only", False)
    if not isinstance(local_only, bool):
        fail_closed("LAUNCH_CONFIG_INVALID: local_only must be a boolean")
    out = config.get("out")
    if not isinstance(out, str) or not out.strip():
        fail_closed("LAUNCH_OUTPUT_MISSING: config out directory is required")
    values.update(
        {
            "out": Path(out),
            "method": config.get("method"),
            "repo_id": None if local_only else config.get("target_repo") or None,
            "log_repo_id": config.get("log_repo_id") or None,
        }
    )
    return values


def _refuse_cli_overrides(args: argparse.Namespace, decision: dict) -> None:
    if args.max_samples is not None:
        fail_closed(
            "LAUNCH_SAMPLE_CAP_FORBIDDEN: --max-samples cannot lower the corpus floor"
        )
    config = decision["config"]
    if args.model is not None and args.model != decision["student_id"]:
        fail_closed("LAUNCH_CLI_OVERRIDE: --model does not match the student pin")
    if args.datasets is not None and args.datasets != decision["dataset_id"]:
        fail_closed("LAUNCH_CLI_OVERRIDE: --datasets does not match the dataset pin")
    if args.method is not None and args.method != config.get("method"):
        fail_closed("LAUNCH_CLI_OVERRIDE: --method does not match the config")
    if args.repo_id is not None and args.repo_id != config.get("target_repo"):
        fail_closed("LAUNCH_CLI_OVERRIDE: --repo-id does not match target_repo")
    if args.log_repo_id is not None and args.log_repo_id != config.get("log_repo_id"):
        fail_closed("LAUNCH_CLI_OVERRIDE: --log-repo-id does not match the config")
    if args.out is not None and str(args.out) != str(config.get("out")):
        fail_closed("LAUNCH_CLI_OVERRIDE: --out does not match the config")
    effective = _effective_training_values(config)
    explicit_flags = (
        ("--epochs", args.epochs, "epochs", float),
        ("--lr", args.lr, "lr", float),
        ("--seqlen", args.seqlen, "seqlen", int),
        ("--batch-size", args.batch_size, "batch_size", int),
        ("--grad-accum", args.grad_accum, "grad_accum", int),
        ("--seed", args.seed, "seed", int),
    )
    for flag, given, key, caster in explicit_flags:
        if given is None:
            continue
        if caster(given) != effective[key]:
            fail_closed(
                f"LAUNCH_CLI_OVERRIDE: {flag} does not match the validated config"
            )
    if args.pack and effective["pack"] is not True:
        fail_closed("LAUNCH_CLI_OVERRIDE: --pack does not match the validated config")


def _train_after_gates(decision: dict, config_path: Path) -> None:
    """Import the training stack only after a second local contract check."""
    recheck = _contract().evaluate_path(config_path, expected_kind="sft")
    if not recheck["ok"]:
        fail_closed("LAUNCH_CONTRACT_REJECTED: " + ",".join(recheck["codes"]))
    # Two valid decisions can describe different recipes or held-out data.
    # Compare the full deterministic decision before using the first snapshot.
    if recheck != decision or recheck["accepted_examples"] < _contract().MIN_ACCEPTED_EXAMPLES:
        fail_closed("LAUNCH_ADMISSION_MISMATCH: launch inputs changed after the contract")

    args = _hyperparameters(decision["config"])
    if args["repo_id"]:
        fail_closed(
            "DIRECT_HUB_PUBLISH_DISABLED: set local_only=true in the config for local training; "
            "export artifacts and use .github/workflows/model-publish-gate.yml"
        )
    compat = _compat()
    compat.require_unused_receipt(Path(args["out"]) / "train-receipt.json")
    if not os.environ.get("HF_TOKEN"):
        fail_closed(
            "HF_TOKEN is not set; authenticated model and dataset access require it."
        )

    try:
        nemotron = compat.nemotron_base(
            decision["student_id"], decision["student_revision"]
        )
    except RuntimeError as exc:
        fail_closed(f"NEMOTRON_PIN: {exc}")
    if nemotron is not None:
        _nemotron_wave().train_after_gates(
            decision, args, compat, nemotron, _contract(), fail_closed
        )
        return
    try:
        qwen35 = compat.qwen35_base(
            decision["student_id"], decision["student_revision"]
        )
    except RuntimeError as exc:
        fail_closed(f"QWEN35_PIN: {exc}")
    if qwen35 is not None:
        _qwen35_wave().train_after_gates(
            decision, args, compat, qwen35, _contract(), fail_closed
        )
        return

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        fail_closed("unsloth is not installed. pip install unsloth")

    import torch

    if not torch.cuda.is_available():
        fail_closed("CUDA is not available; this trainer requires one GPU.")

    load = compat.unsloth_load_kwargs(torch, load_in_4bit=args["method"] == "qlora")
    snapshot = compat.pinned_snapshot(
        decision["student_id"], decision["student_revision"]
    )
    adapter_base = compat.adapter_base(snapshot)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=snapshot,
        # Unsloth otherwise maps known ids to its own pre-quantized repositories.
        use_exact_model_name=True,
        max_seq_length=args["seqlen"],
        dtype=load["dtype"],
        load_in_4bit=load["load_in_4bit"],
    )
    try:
        compat.require_chat_template(tokenizer)
        compat.require_padding_token(tokenizer)
    except RuntimeError as exc:
        fail_closed(f"TOKENIZER: {exc}")

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    from peft import PeftModel

    already_peft = isinstance(model, PeftModel)
    if already_peft:
        print("loaded model already carries LoRA adapters; skipping get_peft_model")
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=target_modules,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args["seed"],
        )
        compat.name_adapter_base(
            model, decision["student_id"], decision["student_revision"]
        )

    from datasets import load_dataset

    print(f"loading pinned local corpus: {decision['train_jsonl']}")
    frame = load_dataset("json", data_files=decision["train_jsonl"], split="train")
    keep = [c for c in ("messages", "conversations") if c in frame.column_names]
    if keep:
        frame = frame.select_columns(keep)
    data = frame
    print(f"merged corpus: {len(data)} examples")

    def add_text(example):
        return compat.render_chat_example(tokenizer, example)

    before = len(data)
    try:
        data = data.map(add_text, desc="applying chat template")
    except RuntimeError as exc:
        fail_closed(f"CHAT_TEMPLATE: {exc}")
    data = data.filter(lambda e: e["text"], desc="dropping non-chat rows")
    dropped = before - len(data)
    if dropped:
        print(
            f"dropped {dropped} non-chat row(s) (spec/manifest metadata without messages/conversations)"
        )
    if len(data) < _contract().MIN_ACCEPTED_EXAMPLES:
        fail_closed(
            f"LAUNCH_CORPUS_FLOOR: {len(data)} chat examples remain; "
            f"launch requires {_contract().MIN_ACCEPTED_EXAMPLES}"
        )

    from trl import SFTTrainer, SFTConfig

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data,
        args=SFTConfig(
            output_dir=str(args["out"]),
            per_device_train_batch_size=args["batch_size"],
            gradient_accumulation_steps=args["grad_accum"],
            num_train_epochs=args["epochs"],
            learning_rate=args["lr"],
            max_steps=args["max_steps"],
            logging_steps=10,
            save_steps=args["save_steps"],
            save_total_limit=args["save_total_limit"],
            save_strategy=args["save_strategy"],
            **compat.precision_kwargs(torch),
            packing=args["pack"],
            max_length=args["seqlen"],
            seed=args["seed"],
            dataset_text_field="text",
            report_to=[],
        ),
    )

    import threading

    def _upload_log_tail(api, tag: str) -> None:
        try:
            log_path = Path(os.environ.get("SZL_TRAIN_LOG", "/opt/szl/train.log"))
            if log_path.is_file():
                lines = log_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[-200:]
                api.upload_file(
                    path_or_fileobj="\n".join(lines).encode(),
                    path_in_repo=f"{Path(args['out']).name}-train.log",
                    repo_id=args["log_repo_id"],
                    repo_type="dataset",
                    commit_message=f"chore: wave log {tag}",
                )
        except Exception as exc:
            print(f"log-forward skipped ({tag}): {type(exc).__name__}", file=sys.stderr)

    def _forward_logs() -> None:
        import time as _time
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        while True:
            _time.sleep(600)
            _upload_log_tail(api, "heartbeat")

    if args["log_repo_id"]:
        threading.Thread(target=_forward_logs, daemon=True).start()

    resume_checkpoint = _configure_checkpointing(trainer, args, decision["config"])
    if resume_checkpoint is not None:
        print(f"resuming from {resume_checkpoint}")

    print("training start")
    train_output = trainer.train(
        resume_from_checkpoint=None
        if resume_checkpoint is None
        else str(resume_checkpoint)
    )
    trainer.save_model(str(args["out"]))
    tokenizer.save_pretrained(str(args["out"]))

    receipt = {
        "model": decision["student_id"],
        "student_revision": decision["student_revision"],
        "adapter_base": adapter_base,
        "dataset": decision["dataset_id"],
        "dataset_revision": decision["dataset_revision"],
        "stage": "SFT",
        "corpus_sha256": decision["corpus_sha256"],
        "holdout_sha256": decision["holdout_sha256"],
        "accepted_examples": decision["accepted_examples"],
        "train_jsonl": decision["train_jsonl"],
        "method": args["method"],
        "epochs": args["epochs"],
        "lr": args["lr"],
        "seqlen": args["seqlen"],
        "pack": args["pack"],
        "seed": args["seed"],
        "max_steps": args["max_steps"],
        "save_steps": args["save_steps"],
        "save_total_limit": args["save_total_limit"],
        "save_strategy": args["save_strategy"],
        "resume_from_checkpoint": args["resume_from_checkpoint"],
        "resumed_from": None
        if resume_checkpoint is None
        else resume_checkpoint.name,
        "steps": int(trainer.state.global_step),
        "launch_contract": _contract().SCHEMA,
    }
    receipt_path = Path(args["out"]) / "train-receipt.json"
    digest = compat.finalize_training_receipt(receipt_path, receipt, train_output)
    print(f"receipt written: {receipt_path} sha256={digest}")

    if args["log_repo_id"]:
        from huggingface_hub import HfApi

        _upload_log_tail(HfApi(token=os.environ["HF_TOKEN"]), "final")

    if args["repo_id"]:
        fail_closed(
            "DIRECT_HUB_PUBLISH_DISABLED: export artifacts and use "
            ".github/workflows/model-publish-gate.yml"
        )

    print("wave complete")


def _qwen35_wave():
    path = Path(__file__).resolve().parent / "qwen35_wave.py"
    spec = importlib.util.spec_from_file_location("szl_qwen35_wave", path)
    if spec is None or spec.loader is None:
        fail_closed(f"QWEN35_WAVE_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _nemotron_wave():
    path = Path(__file__).resolve().parent / "nemotron_wave.py"
    spec = importlib.util.spec_from_file_location("szl_nemotron_wave", path)
    if spec is None or spec.loader is None:
        fail_closed(f"NEMOTRON_WAVE_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.config is None:
        fail_closed(
            "LAUNCH_CONFIG_REQUIRED: training launch takes --config. "
            "The shared launch contract runs before any model load."
        )
    decision = _contract().evaluate_path(args.config, expected_kind="sft")
    if not decision["ok"]:
        fail_closed("LAUNCH_CONTRACT_REJECTED: " + ",".join(decision["codes"]))
    _refuse_cli_overrides(args, decision)
    _train_after_gates(decision, args.config)


if __name__ == "__main__":
    main()
