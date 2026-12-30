#!/usr/bin/env python3
"""Candidate-only CPU merge parity diagnostic; not a bake, quality gate or release.

Isolated Linux CPU host only. All inputs, exact package pins and a trusted base
config hash must already be staged. --output-dir must be an existing, empty,
exclusively owned directory on durable storage. This program creates model/
and receipt.json there; it never publishes. A supervisor must enforce time and
memory limits. Failure can leave partial output; no cleanup is attempted.

Usage: python -B cpu_merge_probe.py --base-dir /absolute/base
  --adapter-dir /absolute/adapter --forge-guard /absolute/adapter_guard.py
  --base-config-sha256 TRUSTED_SHA256 --output-dir /absolute/empty-directory
  --python-version X.Y.Z --torch-version V --transformers-version V
  --peft-version V --safetensors-version V --accelerate-version V

Requires an adjacent cpu_attachment_probe.py whose SHA-256 is one of the reviewed pins below.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import sys
import time
import types

sys.dont_write_bytecode = True

HELPER_SHA256S = frozenset({
    "49c019cdf11d74877a61f4b6be2bdf96e4d9a614d082c906c7d19223a6eaaa58",
    "c3f1a19418fd30f07715658bb03efccd3b51a2879f62d5daadbfe874745c5ba4",
})
RTOL = 1e-4
ATOL = 1e-4


def load_helper():
    # Read and execute only the exact reviewed helper bytes, never import by name.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_attachment_probe.py")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 128 * 1024:
            raise RuntimeError("invalid attachment helper")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            source = stream.read(128 * 1024 + 1)
        helper_sha = hashlib.sha256(source).hexdigest()
        if helper_sha not in HELPER_SHA256S:
            raise RuntimeError("attachment helper SHA-256 mismatch")
    finally:
        if fd >= 0:
            os.close(fd)
    module = types.ModuleType("pinned_cpu_attachment_probe")
    exec(compile(source, path, "exec"), module.__dict__)
    module.HELPER_SOURCE_SHA256 = helper_sha
    return module


def open_directory(path):
    if (os.name != "posix" or not hasattr(os, "O_DIRECTORY")
            or not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd):
        raise RuntimeError("secure POSIX directory opens unavailable")
    if not path.startswith("/") or "\x00" in path:
        raise RuntimeError("output path must be absolute")
    parts = path.split("/")[1:]
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise RuntimeError("output path must be normalized")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def directory_identity(fd):
    st = os.fstat(fd)
    return (st.st_dev, st.st_ino, st.st_mode)


def check_directory_identity(path, fd):
    other = open_directory(path)
    try:
        if directory_identity(fd) != directory_identity(other):
            raise RuntimeError("output directory path changed")
    finally:
        os.close(other)


def storage_identity(t):
    # Exact aliases only: same storage, dtype, offset, shape and strides.
    return (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(),
            t.storage_offset(), tuple(t.shape), tuple(t.stride()), str(t.dtype))


def normalized_config(value):
    if isinstance(value, dict):
        return {k: normalized_config(v) for k, v in value.items()
                if k != "_name_or_path"}
    if isinstance(value, list):
        return [normalized_config(v) for v in value]
    return value


def verify_saved_model(model_dir, model, guard, helper, torch, safe_open, AutoConfig):
    """Compare every serialized tensor and every state key, allowing exact tied aliases."""
    files = set(os.listdir(model_dir))
    if "config.json" not in files:
        raise RuntimeError("saved model config missing")
    index_name = "model.safetensors.index.json"
    if index_name in files:
        with helper.checked_file(model_dir + "/" + index_name) as f:
            index = helper.unique_json(helper.small_bytes(f), guard)
        if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
            raise RuntimeError("invalid weight index")
        weight_map = index["weight_map"]
        if not weight_map or not all(isinstance(k, str) and isinstance(v, str)
                                     for k, v in weight_map.items()):
            raise RuntimeError("invalid weight map")
        shards = set(weight_map.values())
        if not all(re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", n)
                   for n in shards):
            raise RuntimeError("unexpected shard name")
    else:
        if "model.safetensors" not in files:
            raise RuntimeError("saved safetensors model missing")
        weight_map = None
        shards = {"model.safetensors"}
    allowed = {"config.json", "generation_config.json", index_name} | shards
    if files - allowed or not shards.issubset(files):
        raise RuntimeError("unexpected or missing model output files")

    with helper.checked_file(model_dir + "/config.json") as f:
        saved_config = helper.unique_json(helper.small_bytes(f), guard)
    if not isinstance(saved_config, dict):
        raise RuntimeError("saved model config is not an object")
    restored_config = AutoConfig.from_pretrained(model_dir, local_files_only=True,
                                                  trust_remote_code=False)
    if (type(restored_config).__name__ != type(model.config).__name__
            or normalized_config(restored_config.to_dict())
            != normalized_config(model.config.to_dict())):
        raise RuntimeError("saved model config does not round-trip")
    if "generation_config.json" in files:
        with helper.checked_file(model_dir + "/generation_config.json") as f:
            generation_config = helper.unique_json(helper.small_bytes(f), guard)
        if not isinstance(generation_config, dict):
            raise RuntimeError("invalid saved generation config")

    state = model.state_dict()
    if not state:
        raise RuntimeError("merged model state is empty")
    seen = set()
    aliases = set()
    for shard in sorted(shards):
        path = model_dir + "/" + shard
        # The open handle and path identity must remain stable during safetensors access.
        with helper.checked_file(path):
            with safe_open(path, framework="pt", device="cpu") as data:
                keys = set(data.keys())
                if not keys or seen.intersection(keys):
                    raise RuntimeError("empty shard or duplicate serialized key")
                if weight_map is not None and keys != {k for k, v in weight_map.items() if v == shard}:
                    raise RuntimeError("saved shard keys disagree with index")
                for key in keys:
                    if key not in state:
                        raise RuntimeError("unexpected serialized state key")
                    actual, expected = data.get_tensor(key), state[key].detach()
                    if (expected.device.type != "cpu" or actual.shape != expected.shape
                            or actual.dtype != expected.dtype or not torch.equal(actual, expected)):
                        raise RuntimeError("saved tensor differs from merged state: " + key)
                    if expected.numel():
                        aliases.add(storage_identity(expected))
                seen.update(keys)
    if weight_map is not None and seen != set(weight_map):
        raise RuntimeError("index does not cover saved tensors")
    tied = []
    for key in set(state) - seen:
        tensor = state[key].detach()
        if not tensor.numel() or storage_identity(tensor) not in aliases:
            raise RuntimeError("merged state key missing from saved weights: " + key)
        tied.append(key)

    # Hash every produced model file after byte/value inspection.
    hashes = {}
    for name in sorted(files):
        with helper.checked_file(model_dir + "/" + name) as f:
            hashes["model/" + name] = helper.digest(f)
    return hashes, len(state), len(seen), sorted(tied)


def run(args, helper):
    require = helper.require
    require(platform.python_version() == args.python_version, "Python version mismatch")
    pins = {p: getattr(args, p + "_version") for p in helper.PACKAGES}
    require(all(re.fullmatch(r"[A-Za-z0-9.+!-]+", v) for v in pins.values()),
            "invalid exact version pin")
    versions = {p: importlib.metadata.version(p) for p in helper.PACKAGES}
    require(versions == pins, "installed package versions do not match pins")
    require(re.fullmatch(r"[0-9a-f]{64}", args.base_config_sha256) is not None,
            "base config SHA-256 must be lowercase hex")
    helper.directory_contents(args.base_dir, {"config.json", "model.safetensors"})
    helper.directory_contents(args.adapter_dir, {"adapter_config.json", "adapter_model.safetensors"})
    paths = {"base_weights": args.base_dir + "/model.safetensors",
             "base_config": args.base_dir + "/config.json",
             "adapter_weights": args.adapter_dir + "/adapter_model.safetensors",
             "adapter_config": args.adapter_dir + "/adapter_config.json",
             "forge_guard": args.forge_guard}
    hashes = {"base_weights": helper.BASE_SHA, "base_config": args.base_config_sha256,
              "adapter_weights": helper.ADAPTER_SHA, "adapter_config": helper.CONFIG_SHA,
              "forge_guard": helper.GUARD_SHA}
    output_fd = open_directory(args.output_dir)
    started = time.monotonic()
    try:
        require(not os.listdir(output_fd), "output directory must be empty")
        with ExitStack() as stack:
            handles = {k: stack.enter_context(helper.checked_file(p)) for k, p in paths.items()}
            for name, f in handles.items():
                require(helper.digest(f) == hashes[name], name + " SHA-256 mismatch")
            guard_source = helper.small_bytes(handles["forge_guard"], 128 * 1024)
            guard = types.ModuleType("pinned_forge_adapter_guard")
            exec(compile(guard_source, "pinned_forge_adapter_guard.py", "exec"), guard.__dict__)
            base_config = helper.unique_json(helper.small_bytes(handles["base_config"]), guard)
            adapter_config = helper.unique_json(helper.small_bytes(handles["adapter_config"]), guard)
            require(isinstance(base_config, dict) and isinstance(adapter_config, dict),
                    "config must be an object")
            text_config = base_config.get("text_config")
            require(base_config.get("model_type") == "qwen3_5"
                    and base_config.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
                    and isinstance(base_config.get("vision_config"), dict)
                    and isinstance(text_config, dict)
                    and text_config.get("model_type") == "qwen3_5_text"
                    and text_config.get("num_hidden_layers") == 24,
                    "unexpected multimodal base config")
            require(adapter_config.get("base_model_name_or_path") in
                    (helper.BASE_REPO, "unsloth/Qwen3.5-0.8B")
                    and adapter_config.get("peft_type") == "LORA"
                    and adapter_config.get("task_type") == "CAUSAL_LM",
                    "unexpected adapter config")

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            os.environ["OMP_NUM_THREADS"] = "2"
            os.environ["MKL_NUM_THREADS"] = "2"
            import torch
            from transformers import AutoConfig, AutoModelForImageTextToText
            from peft import PeftModel
            from safetensors import safe_open

            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.manual_seed(0)
            torch.use_deterministic_algorithms(True)
            base, info = AutoModelForImageTextToText.from_pretrained(
                args.base_dir, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.float32, device_map=None,
                output_loading_info=True)
            require(type(base).__name__ == "Qwen3_5ForConditionalGeneration",
                    "unexpected loaded model class")
            require(not info.get("missing_keys") and not info.get("unexpected_keys")
                    and not info.get("mismatched_keys") and not info.get("error_msgs"),
                    "base loader reported weight problems")
            model = PeftModel.from_pretrained(base, args.adapter_dir, adapter_name="default",
                                               is_trainable=False, local_files_only=True,
                                               autocast_adapter_dtype=False)
            model.eval()
            require(all(p.device.type == "cpu" for p in model.parameters()),
                    "parameters are not all on CPU")
            structural = guard.assert_adapter_applied(model, Path(args.adapter_dir),
                                                      expected_adapter="default")
            require(structural["adapter_activation"]["available_adapters"] == ["default"],
                    "unexpected additional adapters in diagnostic model")
            with safe_open(paths["adapter_weights"], framework="pt", device="cpu") as ckpt:
                keys = set(ckpt.keys())
                require(len(keys) == 192 and structural["checkpoint_tensors"] == 192
                        and guard.live_lora_keys(model, expected_adapter="default") == keys,
                        "checkpoint/live key coverage mismatch")
                live = dict(model.named_parameters())
                conversions = set()
                for key in sorted(keys):
                    require(key.endswith((".lora_A.weight", ".lora_B.weight")),
                            "unexpected checkpoint tensor name")
                    target = key[:-len(".weight")] + ".default.weight"
                    require(target in live, "missing live adapter parameter")
                    saved, loaded = ckpt.get_tensor(key), live[target].detach()
                    require(saved.shape == loaded.shape and loaded.device.type == "cpu",
                            "adapter tensor shape or device mismatch")
                    converted = saved.to(dtype=loaded.dtype)
                    require(torch.equal(converted.to(dtype=saved.dtype), saved)
                            and torch.equal(converted, loaded), "adapter tensor values differ")
                    conversions.add(str(saved.dtype) + " -> " + str(loaded.dtype))
            del live
            ids = torch.tensor([helper.TOKEN_IDS], dtype=torch.long, device="cpu")
            require(max(helper.TOKEN_IDS) < int(text_config["vocab_size"]),
                    "token ID out of range")
            mask = torch.ones_like(ids)
            with torch.inference_mode():
                enabled = model.base_model.model(input_ids=ids, attention_mask=mask,
                                                 use_cache=False, return_dict=True).logits.float()
            require(bool(torch.isfinite(enabled).all()), "non-finite enabled logits")
            guard._adapter_activation(model, "default")
            merged = model.merge_and_unload(safe_merge=True)
            merged.eval()
            require(type(merged).__name__ == "Qwen3_5ForConditionalGeneration",
                    "unexpected merged model class")
            require(all(p.device.type == "cpu" for p in merged.parameters()),
                    "merged model is not CPU-only")
            require(not any(".lora_" in n for n, _ in merged.named_parameters()),
                    "LoRA parameters remain after merge")
            with torch.inference_mode():
                merged_logits = merged(input_ids=ids, attention_mask=mask,
                                       use_cache=False, return_dict=True).logits.float()
            require(enabled.shape == merged_logits.shape and enabled.ndim == 3
                    and enabled.shape[0] == 1 and enabled.shape[1] == len(helper.TOKEN_IDS),
                    "unexpected logits shape")
            require(bool(torch.isfinite(merged_logits).all()), "non-finite merged logits")
            delta = (enabled - merged_logits).abs()
            max_delta, mean_delta = float(delta.max().item()), float(delta.mean().item())
            require(math.isfinite(max_delta) and math.isfinite(mean_delta)
                    and torch.allclose(merged_logits, enabled, rtol=RTOL, atol=ATOL),
                    "merged logits exceed numerical tolerance")

            # Atomic creation in an empty, exclusively owned output root. No existing
            # output is intentionally overwritten; concurrent writers are unsupported.
            check_directory_identity(args.output_dir, output_fd)
            require(not os.listdir(output_fd), "output directory changed")
            os.mkdir("model", mode=0o700, dir_fd=output_fd)
            model_dir = args.output_dir + "/model"
            merged.save_pretrained(model_dir, safe_serialization=True, max_shard_size="2GB")
            output_hashes, state_count, serialized_count, tied = verify_saved_model(
                model_dir, merged, guard, helper, torch, safe_open, AutoConfig)
            # Reopen the serialized checkpoint through the production architecture,
            # then compare the same bounded forward pass. This is still not a gate.
            reloaded, reload_info = AutoModelForImageTextToText.from_pretrained(
                model_dir, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.float32, device_map=None,
                output_loading_info=True)
            require(type(reloaded).__name__ == "Qwen3_5ForConditionalGeneration",
                    "unexpected reloaded model class")
            require(not reload_info.get("missing_keys") and not reload_info.get("unexpected_keys")
                    and not reload_info.get("mismatched_keys") and not reload_info.get("error_msgs"),
                    "reloaded model reported weight problems")
            require(all(p.device.type == "cpu" for p in reloaded.parameters()),
                    "reloaded model is not CPU-only")
            reloaded.eval()
            with torch.inference_mode():
                reloaded_logits = reloaded(input_ids=ids, attention_mask=mask,
                                           use_cache=False, return_dict=True).logits.float()
            require(reloaded_logits.shape == merged_logits.shape
                    and bool(torch.isfinite(reloaded_logits).all())
                    and torch.allclose(reloaded_logits, merged_logits, rtol=RTOL, atol=ATOL),
                    "reloaded logits exceed numerical tolerance")
            reload_delta = float((reloaded_logits - merged_logits).abs().max().item())
            require(math.isfinite(reload_delta), "non-finite reload difference")
            require(set(os.listdir(output_fd)) == {"model"}, "unexpected output root contents")
            check_directory_identity(args.output_dir, output_fd)
            for name, f in handles.items():
                require(helper.digest(f) == hashes[name], name + " changed during diagnostic")
            helper.directory_contents(args.base_dir, {"config.json", "model.safetensors"})
            helper.directory_contents(args.adapter_dir, {"adapter_config.json", "adapter_model.safetensors"})
            # ExitStack must verify every input identity before a success receipt exists.
            receipt = {
                "schema": "szl.candidate-cpu-merge-diagnostic/v1",
                "status": "CANDIDATE_CPU_MERGE_DIAGNOSTIC_PASS",
                "diagnostic_only": True, "signature_status": "UNSIGNED",
                "production_ready": False, "publication_eligible": False,
                "runtime_authority": False, "bake_recovered": False,
                "base_repo_declared": helper.BASE_REPO,
                "base_revision_declared": helper.BASE_REV,
                "base_revision_scope": "shard matched; config/revision provenance depends on operator",
                "adapter_repo": helper.ADAPTER_REPO, "adapter_revision": helper.ADAPTER_REV,
                "input_paths": paths, "input_sha256": hashes,
                "attachment_helper_sha256": helper.HELPER_SOURCE_SHA256,
                "base_config_hash_source": "operator-supplied trusted pin",
                "python": platform.python_version(), "versions": versions,
                "loader": "AutoModelForImageTextToText",
                "model_class": type(merged).__name__, "device": "cpu", "dtype": "float32",
                "threads": 2, "interop_threads": 1, "seed": 0,
                "structural_report": structural, "checkpoint_tensors_compared": len(keys),
                "tensor_dtype_conversions": sorted(conversions),
                "input_ids": helper.TOKEN_IDS, "logits_shape": list(enabled.shape),
                "rtol": RTOL, "atol": ATOL, "absolute_delta_max": max_delta,
                "absolute_delta_mean": mean_delta,
                "reload_absolute_delta_max": reload_delta,
                "enabled_first_logits": enabled[0, -1, :5].tolist(),
                "merged_first_logits": merged_logits[0, -1, :5].tolist(),
                "state_keys": state_count, "serialized_tensor_keys": serialized_count,
                "exact_tied_state_aliases": tied, "output_sha256": output_hashes,
                "scope": "single tiny forward parity and serialization diagnostic; no quality or release claim",
                "utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        check_directory_identity(args.output_dir, output_fd)
        require(set(os.listdir(output_fd)) == {"model"}, "output changed before receipt")
        payload = (json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        # Only publish the receipt name after all bytes are flushed. Hard-linking
        # fails if that name already exists; a failed write leaves no success receipt.
        receipt_fd = os.open("receipt.pending", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=output_fd)
        with os.fdopen(receipt_fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link("receipt.pending", "receipt.json", src_dir_fd=output_fd,
                dst_dir_fd=output_fd, follow_symlinks=False)
        # Retain the pending hard link as evidence; do not delete files.
        return receipt
    finally:
        os.close(output_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base-dir", "adapter-dir", "forge-guard", "base-config-sha256",
                 "output-dir", "python-version", "torch-version", "transformers-version",
                 "peft-version", "safetensors-version", "accelerate-version"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        helper = load_helper()
        try:
            receipt = run(args, helper)
        except helper.Reject as exc:
            print(json.dumps({"status": "FAIL_CLOSED", "diagnostic_only": True,
                              "production_ready": False, "reason": str(exc)}), file=sys.stderr)
            return 1
    except (OSError, ValueError, KeyError, RuntimeError,
            importlib.metadata.PackageNotFoundError) as exc:
        print(json.dumps({"status": "FAIL_CLOSED", "diagnostic_only": True,
                          "production_ready": False, "reason": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

