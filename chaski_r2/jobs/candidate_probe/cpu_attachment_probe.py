#!/usr/bin/env python3
"""R2 candidate-only CPU attachment diagnostic. Never a bake, gate or production authority.

Run only on an isolated, resource-limited Linux CPU host with pre-staged inputs:
  python -B cpu_attachment_probe.py --base-dir /absolute/base --adapter-dir /absolute/adapter \
    --forge-guard /absolute/adapter_guard.py --base-config-sha256 TRUSTED_SHA256 \
    --python-version X.Y.Z --torch-version V --transformers-version V \
    --peft-version V --safetensors-version V --accelerate-version V

The two input directories must each contain exactly the two named files below.
Supply package versions and the base config hash from a separately trusted source.
A supervisor must enforce wall-clock and memory limits; this script starts no jobs.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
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

BASE_REPO = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER_REPO = "SZLHOLDINGS/chaski-r2"
ADAPTER_REV = "661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd"
BASE_SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
ADAPTER_SHA = "6f12981ea5df5e22d3493eefb20d75db75c1c88961ba6621a35af09edd0cdde6"
CONFIG_SHA = "d36472a3100231dfdf0c4aa16d3a80cb8ab53c86af33a15172b06f9d9a313193"
GUARD_SHA = "ad2cb8334cddf28782dc3d858d9ccfd5f0de7f892bc02b4447b7180fab525cd2"
PACKAGES = ("torch", "transformers", "peft", "safetensors", "accelerate")
TOKEN_IDS = [1, 2, 3, 4]
CHUNK = 1024 * 1024
MAX_SMALL = 1024 * 1024


class Reject(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Reject(reason)


def identity(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def open_nofollow(path):
    require(os.name == "posix" and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd,
            "secure POSIX no-follow opens unavailable")
    require(isinstance(path, str) and path.startswith("/") and "\x00" not in path,
            "paths must be absolute POSIX paths")
    parts = path.split("/")[1:]
    require(bool(parts) and all(p not in ("", ".", "..") for p in parts),
            "paths must be normalized")
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                          dir_fd=directory)
            os.close(directory)
            directory = nxt
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW
                     | getattr(os, "O_NONBLOCK", 0), dir_fd=directory)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise Reject("input must be a regular file")
        return fd
    finally:
        os.close(directory)


@contextmanager
def checked_file(path):
    f = os.fdopen(open_nofollow(path), "rb", buffering=0)
    initial = identity(os.fstat(f.fileno()))
    try:
        initial_digest = digest(f)
        yield f
        require(identity(os.fstat(f.fileno())) == initial, "input changed")
        require(digest(f) == initial_digest, "input contents changed")
        again = open_nofollow(path)
        try:
            require(identity(os.fstat(again)) == initial, "input path changed")
        finally:
            os.close(again)
    finally:
        f.close()


def digest(f):
    f.seek(0)
    h = hashlib.sha256()
    while True:
        block = f.read(CHUNK)
        if not block:
            return h.hexdigest()
        h.update(block)


def small_bytes(f, limit=MAX_SMALL):
    f.seek(0)
    data = f.read(limit + 1)
    require(len(data) <= limit and len(data) == os.fstat(f.fileno()).st_size,
            "small input is oversized or changed")
    return data


def unique_json(data, guard):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=guard._unique_object,
                          parse_constant=guard._reject_constant)
    except (ValueError, UnicodeError, RecursionError, guard.InvalidAdapterCheckpoint) as exc:
        raise Reject("invalid or duplicate-key JSON") from exc


def directory_contents(directory, expected):
    require(directory.startswith("/") and not directory.endswith("/"),
            "directories must be absolute normalized paths without a trailing slash")
    require(set(os.listdir(directory)) == expected, "unexpected directory contents")


def require_single_adapter(structural):
    require(structural["adapter_activation"]["available_adapters"] == ["default"],
            "unexpected additional adapters in diagnostic model")


def run(args):
    require(platform.python_version() == args.python_version, "Python version mismatch")
    expected_versions = {name: getattr(args, name + "_version") for name in PACKAGES}
    require(all(re.fullmatch(r"[A-Za-z0-9.+!-]+", v) for v in expected_versions.values()),
            "invalid exact version pin")
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    require(versions == expected_versions, "installed package versions do not match pins")
    require(re.fullmatch(r"[0-9a-f]{64}", args.base_config_sha256) is not None,
            "base config SHA-256 must be lowercase hex")
    base_dir, adapter_dir = args.base_dir, args.adapter_dir
    directory_contents(base_dir, {"config.json", "model.safetensors"})
    directory_contents(adapter_dir, {"adapter_config.json", "adapter_model.safetensors"})
    paths = {
        "base_weights": base_dir + "/model.safetensors",
        "base_config": base_dir + "/config.json",
        "adapter_weights": adapter_dir + "/adapter_model.safetensors",
        "adapter_config": adapter_dir + "/adapter_config.json",
        "forge_guard": args.forge_guard,
    }
    pins = {"base_weights": BASE_SHA, "base_config": args.base_config_sha256,
            "adapter_weights": ADAPTER_SHA, "adapter_config": CONFIG_SHA,
            "forge_guard": GUARD_SHA}
    started = time.monotonic()
    with ExitStack() as stack:
        handles = {k: stack.enter_context(checked_file(v)) for k, v in paths.items()}
        for name, f in handles.items():
            require(digest(f) == pins[name], name + " SHA-256 mismatch")
        guard_src = small_bytes(handles["forge_guard"], 128 * 1024)
        guard = types.ModuleType("pinned_forge_adapter_guard")
        exec(compile(guard_src, "pinned_forge_adapter_guard.py", "exec"), guard.__dict__)
        base_config = unique_json(small_bytes(handles["base_config"]), guard)
        adapter_config = unique_json(small_bytes(handles["adapter_config"]), guard)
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
                (BASE_REPO, "unsloth/Qwen3.5-0.8B")
                and adapter_config.get("peft_type") == "LORA"
                and adapter_config.get("task_type") == "CAUSAL_LM",
                "unexpected adapter config")

        # Process-local settings before importing model libraries. No network fallback.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        import torch
        from transformers import AutoModelForImageTextToText
        from peft import PeftModel
        from safetensors import safe_open

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        base, info = AutoModelForImageTextToText.from_pretrained(
            base_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32, device_map=None,
            output_loading_info=True)
        require(type(base).__name__ == "Qwen3_5ForConditionalGeneration",
                "unexpected loaded model class")
        require(not info.get("missing_keys") and not info.get("unexpected_keys")
                and not info.get("mismatched_keys") and not info.get("error_msgs"),
                "base loader reported missing, unexpected, mismatched or failed weights")
        model = PeftModel.from_pretrained(
            base, adapter_dir, adapter_name="default", is_trainable=False,
            local_files_only=True, autocast_adapter_dtype=False)
        model.eval()
        require(all(p.device.type == "cpu" for p in model.parameters()),
                "model parameters are not all on CPU")
        structural = guard.assert_adapter_applied(model, Path(adapter_dir),
                                                  expected_adapter="default")
        require_single_adapter(structural)
        with safe_open(paths["adapter_weights"], framework="pt", device="cpu") as checkpoint:
            keys = set(checkpoint.keys())
            require(len(keys) == 192 and structural["checkpoint_tensors"] == 192,
                    "expected exactly 192 checkpoint tensors")
            require(guard.live_lora_keys(model, expected_adapter="default") == keys,
                    "live adapter keys do not exactly match checkpoint")
            live = dict(model.named_parameters())
            tensor_dtypes = set()
            for key in sorted(keys):
                require(key.endswith((".lora_A.weight", ".lora_B.weight")),
                        "unexpected adapter tensor name")
                live_key = key[:-len(".weight")] + ".default.weight"
                require(live_key in live, "checkpoint tensor has no live parameter")
                saved = checkpoint.get_tensor(key)
                loaded = live[live_key].detach()
                require(saved.shape == loaded.shape and saved.device.type == "cpu",
                        "checkpoint/live shape or device mismatch")
                # Conversion must be lossless in both directions; compare every value.
                converted = saved.to(dtype=loaded.dtype)
                require(torch.equal(converted.to(dtype=saved.dtype), saved)
                        and torch.equal(converted, loaded),
                        "checkpoint/live tensor values differ")
                tensor_dtypes.add(str(saved.dtype) + " -> " + str(loaded.dtype))

        ids = torch.tensor([TOKEN_IDS], dtype=torch.long, device="cpu")
        require(max(TOKEN_IDS) < int(text_config["vocab_size"]), "token ID out of range")
        attention = torch.ones_like(ids)
        # Call the loaded multimodal base directly: injected LoRA modules remain active.
        with torch.inference_mode():
            enabled = model.base_model.model(input_ids=ids, attention_mask=attention,
                                             use_cache=False, return_dict=True).logits
            with model.disable_adapter():
                disabled = model.base_model.model(input_ids=ids, attention_mask=attention,
                                                 use_cache=False, return_dict=True).logits
        guard._adapter_activation(model, "default")
        require(enabled.shape == disabled.shape and enabled.ndim == 3
                and enabled.shape[0] == 1 and enabled.shape[1] == len(TOKEN_IDS),
                "unexpected logits shape")
        require(bool(torch.isfinite(enabled).all()) and bool(torch.isfinite(disabled).all()),
                "non-finite logits")
        delta = (enabled.float() - disabled.float()).abs()
        maximum = float(delta.max().item())
        mean = float(delta.mean().item())
        require(math.isfinite(maximum) and math.isfinite(mean) and maximum > 0.0,
                "no finite nonzero forward difference observed")
        result = {
            "status": "CANDIDATE_CPU_DIAGNOSTIC_PASS", "diagnostic_only": True,
            "production_ready": False, "publication_eligible": False,
            "runtime_authority": False, "bake_recovered": False,
            "base_repo_declared": BASE_REPO, "base_revision_declared": BASE_REV,
            "adapter_repo": ADAPTER_REPO, "adapter_revision": ADAPTER_REV,
            "sha256": pins, "base_config_hash_source": "operator-supplied trusted pin",
            "base_revision_scope": "shard hash matched; revision/config provenance not independently established",
            "input_paths": paths, "versions": versions, "python": platform.python_version(),
            "loader": "AutoModelForImageTextToText", "model_class": type(base).__name__,
            "wrapper_class": type(model).__name__, "device": "cpu", "dtype": "float32",
            "threads": 2, "interop_threads": 1, "seed": 0,
            "checkpoint_tensors_compared": len(keys), "tensor_dtype_conversions": sorted(tensor_dtypes),
            "forge_structural_report": structural, "input_ids": TOKEN_IDS,
            "logits_shape": list(enabled.shape), "abs_delta_max": maximum,
            "abs_delta_mean": mean, "nonzero_delta_count": int(torch.count_nonzero(delta).item()),
            "enabled_first_logits": enabled[0, -1, :5].float().tolist(),
            "disabled_first_logits": disabled[0, -1, :5].float().tolist(),
            "scope": "two tiny deterministic forward passes; no quality, gate, bake or deployment claim",
            "utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        # Rehash while the original handles are open, then context exit rechecks
        # handle and path identity. Storage must remain trusted and immutable.
        for name, f in handles.items():
            require(digest(f) == pins[name], name + " changed during diagnostic")
        directory_contents(base_dir, {"config.json", "model.safetensors"})
        directory_contents(adapter_dir, {"adapter_config.json", "adapter_model.safetensors"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base-dir", "adapter-dir", "forge-guard", "base-config-sha256",
                 "python-version", *(p + "-version" for p in PACKAGES)):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
    except (Reject, OSError, ValueError, KeyError, importlib.metadata.PackageNotFoundError) as exc:
        print(json.dumps({"status": "FAIL_CLOSED", "diagnostic_only": True,
                          "production_ready": False, "reason": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

