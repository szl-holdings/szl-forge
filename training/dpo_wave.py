"""Single-GPU DPO preference pass for SZL Forge models (Unsloth backend).

Runs on one A6000-class GPU after an SFT wave. Loads a preference dataset
with `prompt` / `chosen` / `rejected` fields and applies Direct Preference
Optimization on top of the SFT checkpoint. Fails closed on any missing
prerequisite; writes a train receipt like the SFT wave.

Usage:
  python dpo_wave.py --model SZLHOLDINGS/SZL-Khipu-1.5B-sft-v2 \
      --dataset SZLHOLDINGS/governed-sft-mix-v2 \
      --out ./out/khipu-dpo --beta 0.1 --epochs 1
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def fail_closed(message: str) -> None:
    print(f"FAIL-CLOSED: {message}", file=sys.stderr)
    raise SystemExit(1)


def _compat():
    path = Path(__file__).resolve().parent / "trainer_compat.py"
    spec = importlib.util.spec_from_file_location("szl_trainer_compat", path)
    if spec is None or spec.loader is None:
        fail_closed(f"TRAINER_COMPAT_UNREADABLE: missing {path}")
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


def _admission():
    path = Path(__file__).resolve().parent / "wave_admission.py"
    spec = importlib.util.spec_from_file_location("szl_wave_admission", path)
    if spec is None or spec.loader is None:
        fail_closed(f"ADMISSION_UNREADABLE: missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    decision = _admission().evaluate_path(args.config, expected_kind="dpo")
    if not decision["ok"]:
        fail_closed("DPO_ADMISSION_REJECTED: " + ",".join(decision["codes"]))

    if args.repo_id:
        fail_closed(
            "DIRECT_HUB_PUBLISH_DISABLED: omit --repo-id for local training; "
            "export artifacts and use .github/workflows/model-publish-gate.yml"
        )
    compat = _compat()
    compat.require_unused_receipt(Path(args.out) / "train-receipt.json")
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

    load = compat.unsloth_load_kwargs(torch, load_in_4bit=True)
    model_pin = decision["model"]
    load_kwargs = {}
    if model_pin["kind"] == "hub":
        model_name = model_pin["id"]
        load_kwargs["revision"] = model_pin["revision"]
    else:
        model_name = model_pin["path"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=args.seqlen,
        **load_kwargs,
        dtype=load["dtype"],
        load_in_4bit=load["load_in_4bit"],
    )
    try:
        compat.require_padding_token(tokenizer)
    except RuntimeError as exc:
        fail_closed(f"TOKENIZER: {exc}")

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer

    dataset_pin = decision["dataset"]
    if dataset_pin["kind"] == "hub":
        data = load_dataset(dataset_pin["id"], split="train", revision=dataset_pin["revision"])
    else:
        data = load_dataset("json", data_files=dataset_pin["path"], split="train")
    if args.max_samples:
        data = data.select(range(min(args.max_samples, len(data))))
    required = {"prompt", "chosen", "rejected"}
    missing = required - set(data.column_names)
    if missing:
        fail_closed(
            f"dataset lacks preference fields {sorted(missing)}; DPO needs prompt/chosen/rejected."
        )
    if len(data) == 0:
        fail_closed("preference dataset is empty")
    sample = data[0]
    if isinstance(sample.get("prompt"), list):
        try:
            compat.require_chat_template(tokenizer)
        except RuntimeError as exc:
            fail_closed(f"CHAT_TEMPLATE: {exc}")
    print(f"preference pairs: {len(data)}")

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
        "admission_schema": decision["schema"],
        "stage": "DPO",
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "seqlen": args.seqlen,
        "seed": args.seed,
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
