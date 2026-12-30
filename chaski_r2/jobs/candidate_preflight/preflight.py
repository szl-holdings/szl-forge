#!/usr/bin/env python3
"""Read-only, static admission of the published R2 candidate; Linux/POSIX only."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import re
import stat
import struct
import types

WEIGHTS_SHA256 = "6f12981ea5df5e22d3493eefb20d75db75c1c88961ba6621a35af09edd0cdde6"
BASE_WEIGHTS_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
CONFIG_SHA256 = "d36472a3100231dfdf0c4aa16d3a80cb8ab53c86af33a15172b06f9d9a313193"
GUARD_SHA256 = "ad2cb8334cddf28782dc3d858d9ccfd5f0de7f892bc02b4447b7180fab525cd2"
ADAPTER_REVISION = "661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
LOADER = "AutoModelForImageTextToText"
MAX_CONFIG = 1024 * 1024
MAX_GUARD = 128 * 1024
CHUNK = 1024 * 1024
KEY = re.compile(r"^base_model\.model\.model\.language_model\.layers\.(0|[1-9][0-9]*)\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\.lora_([AB])\.weight$")


class Reject(Exception):
    pass


def identity(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def open_nofollow(path):
    # Walk every component relative to an open directory; never follow links.
    if os.name != "posix" or not all(hasattr(os, x) for x in ("O_NOFOLLOW", "O_DIRECTORY")) or os.open not in os.supports_dir_fd:
        raise Reject("secure POSIX no-follow file opens are unavailable")
    if not isinstance(path, str) or not path.startswith("/") or "\x00" in path:
        raise Reject("paths must be absolute POSIX paths")
    parts = path.split("/")[1:]
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise Reject("paths must be normalized and contain no empty, dot, or dot-dot components")
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for component in parts[:-1]:
            nxt = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = nxt
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=directory)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise Reject("input is not a regular file")
        return fd
    finally:
        os.close(directory)


@contextmanager
def checked_file(path):
    fd = open_nofollow(path)
    f = os.fdopen(fd, "rb", buffering=0)
    start = identity(os.fstat(fd))
    try:
        start_digest = digest(f)
        yield f
        if identity(os.fstat(fd)) != start or digest(f) != start_digest:
            raise Reject("input changed during inspection")
        again = open_nofollow(path)
        try:
            if identity(os.fstat(again)) != start:
                raise Reject("input path changed during inspection")
        finally:
            os.close(again)
    finally:
        f.close()


def digest(f):
    f.seek(0)
    h = hashlib.sha256()
    while True:
        chunk = f.read(CHUNK)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def read_small(f, limit):
    f.seek(0)
    data = f.read(limit + 1)
    if len(data) > limit or len(data) != os.fstat(f.fileno()).st_size:
        raise Reject("oversized or short read")
    return data


def load_guard(f):
    source = read_small(f, MAX_GUARD)
    if hashlib.sha256(source).hexdigest() != GUARD_SHA256:
        raise Reject("Forge guard source digest mismatch")
    mod = types.ModuleType("pinned_forge_adapter_guard")
    exec(compile(source, "pinned_forge_adapter_guard.py", "exec"), mod.__dict__)
    return mod


def parse_json(data, guard):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=guard._unique_object,
                          parse_constant=guard._reject_constant)
    except (ValueError, UnicodeError, RecursionError, guard.InvalidAdapterCheckpoint) as e:
        raise Reject("invalid, duplicate-key, or nonstandard JSON") from e


def inspect_header(f, guard):
    f.seek(0)
    size = os.fstat(f.fileno()).st_size
    prefix = f.read(8)
    if len(prefix) != 8:
        raise Reject("truncated safetensors length prefix")
    length = struct.unpack("<Q", prefix)[0]
    if not 2 <= length <= guard.MAX_ADAPTER_HEADER_BYTES or length > size - 8:
        raise Reject("safetensors header length out of bounds")
    body = f.read(length)
    if len(body) != length or not body.startswith(b"{"):
        raise Reject("truncated or malformed safetensors header")
    header = parse_json(body, guard)
    try:
        names = guard._validate_header(header, size - 8 - length)
    except guard.InvalidAdapterCheckpoint as e:
        raise Reject("invalid safetensors layout") from e
    return header, names


def validate_configs(adapter, base, loader):
    if not isinstance(adapter, dict) or not isinstance(base, dict):
        raise Reject("configs must be JSON objects")
    if adapter.get("base_model_name_or_path") not in (BASE_MODEL, "unsloth/Qwen3.5-0.8B"):
        raise Reject("adapter config declares an unexpected base")
    if adapter.get("peft_type") != "LORA" or adapter.get("task_type") != "CAUSAL_LM":
        raise Reject("unexpected adapter type or task")
    rank = adapter.get("r")
    if type(rank) is not int or rank <= 0:
        raise Reject("invalid LoRA rank")
    if (base.get("model_type") != "qwen3_5" or
        base.get("architectures") != ["Qwen3_5ForConditionalGeneration"] or
        not isinstance(base.get("vision_config"), dict) or
        not isinstance(base.get("text_config"), dict) or
        base["text_config"].get("model_type") != "qwen3_5_text" or
        base["text_config"].get("num_hidden_layers") != 24 or loader != LOADER):
        raise Reject("multimodal base configuration or loader class mismatch")
    return rank


def validate_pairs(header, names, rank):
    if len(names) != 192:
        raise Reject("candidate must contain 192 checkpoint tensors")
    pairs = {}
    for name in names:
        match = KEY.fullmatch(name)
        if not match or int(match.group(1)) >= 24:
            raise Reject("unexpected checkpoint tensor name or layer")
        stem = name.rsplit(".lora_", 1)[0]
        pairs.setdefault(stem, {})[match.group(3)] = header[name]
    if len(pairs) != 96:
        raise Reject("candidate must contain 96 distinct LoRA pairs")
    for pair in pairs.values():
        if set(pair) != {"A", "B"}:
            raise Reject("missing LoRA A/B tensor")
        a, b = pair["A"], pair["B"]
        sa, sb = a["shape"], b["shape"]
        if (len(sa) != 2 or len(sb) != 2 or sa[0] != rank or sb[1] != rank or
            sa[1] <= 0 or sb[0] <= 0 or a["dtype"] != b["dtype"]):
            raise Reject("LoRA pair rank, shape or dtype mismatch")
    return len(pairs)


def validate_base_targets(adapter_header, names, base_header):
    """Check LoRA matrix shapes against base headers; this does not load a model."""
    count = 0
    for name in names:
        if not name.endswith(".lora_A.weight"):
            continue
        stem = name[:-len(".lora_A.weight")]
        prefix = "base_model.model."
        if not stem.startswith(prefix):
            raise Reject("unexpected LoRA target prefix")
        target = stem[len(prefix):] + ".weight"
        b_name = stem + ".lora_B.weight"
        if b_name not in adapter_header or target not in base_header:
            raise Reject("missing adapter pair or base target")
        a, b, base = (adapter_header[name]["shape"], adapter_header[b_name]["shape"],
                      base_header[target]["shape"])
        if (any(len(s) != 2 or any(type(x) is not int or x <= 0 for x in s)
                for s in (a, b, base)) or a[0] != b[1] or base != [b[0], a[1]]):
            raise Reject("LoRA target shape mismatch")
        count += 1
    if count != 96:
        raise Reject("expected 96 base target comparisons")
    return count


def run(weights_path, adapter_config_path, base_config_path, guard_path, loader, base_weights_path=None):
    with ExitStack() as stack:
        weights, adapter_file, base_file, guard_file = [stack.enter_context(checked_file(p)) for p in
            (weights_path, adapter_config_path, base_config_path, guard_path)]
        guard = load_guard(guard_file)
        config_bytes = read_small(adapter_file, MAX_CONFIG)
        if hashlib.sha256(config_bytes).hexdigest() != CONFIG_SHA256:
            raise Reject("candidate adapter config SHA-256 mismatch")
        base_bytes = read_small(base_file, MAX_CONFIG)
        rank = validate_configs(parse_json(config_bytes, guard), parse_json(base_bytes, guard), loader)
        header, names = inspect_header(weights, guard)
        pairs = validate_pairs(header, names, rank)
        weights_hash = digest(weights)
        if weights_hash != WEIGHTS_SHA256:
            raise Reject("candidate adapter weights SHA-256 mismatch")
        target_result = "NOT_CHECKED"
        if base_weights_path is not None:
            base_weights = stack.enter_context(checked_file(base_weights_path))
            base_header, _ = inspect_header(base_weights, guard)
            validate_base_targets(header, names, base_header)
            if digest(base_weights) != BASE_WEIGHTS_SHA256:
                raise Reject("candidate base checkpoint SHA-256 mismatch")
            target_result = "MATCH_96_PAIRS"
        result = {"status": "CANDIDATE_STATIC_PREFLIGHT_PASS", "production_ready": False,
                  "publication_eligible": False, "original_bake_recovered": False,
                  "adapter_revision_binding": ADAPTER_REVISION,
                  "adapter_weights_sha256": weights_hash, "adapter_config_sha256": CONFIG_SHA256,
                  "checkpoint_tensors": len(names), "complete_ab_pairs": pairs,
                  "base_model_declared": BASE_MODEL, "base_revision_declared_not_verified": BASE_REVISION,
                  "base_config_sha256_observed_only": hashlib.sha256(base_bytes).hexdigest(),
                  "loader_class_declared_not_loaded": loader,
                  "base_target_compatibility": target_result,
                  "dynamic_attachment": "NOT_CHECKED", "numerical_application": "NOT_CHECKED"}
    # Context exit rechecks all paths and handles before success is returned.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("weights", "adapter-config", "base-config", "forge-guard", "loader-class"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--base-weights", help="optional exact pinned base checkpoint for static target checks")
    args = parser.parse_args()
    try:
        result = run(args.weights, args.adapter_config, args.base_config, args.forge_guard, args.loader_class, args.base_weights)
    except (Reject, OSError, ValueError, OverflowError, RecursionError) as e:
        print(json.dumps({"status": "FAIL_CLOSED", "production_ready": False, "reason": str(e)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

