#!/usr/bin/env python3
"""Candidate-only R2 GGUF diagnostic launcher. Read GGUF_CANDIDATE.md first."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
from datetime import datetime, timezone

BASE = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER = "SZLHOLDINGS/chaski-r2"
ADAPTER_REV = "661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd"
LLAMA_REV = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
HASH = re.compile(r"^[0-9a-f]{64}$")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def load_json(data):
    return json.loads(data, object_pairs_hook=unique_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def clean_path(value, kind):
    p = Path(value)
    need(p.is_absolute() and str(p) == os.path.normpath(str(p)), kind + " must be absolute and normalized")
    current = Path("/")
    for component in p.parts[1:]:
        current = current / component
        need(not current.is_symlink(), kind + " contains a symlink")
    need(p.exists(), kind + " missing")
    return p


def digest(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, "nonregular or hard-linked file: " + str(path))
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        after = os.fstat(fd)
        need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
             == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
             "file changed while hashing: " + str(path))
        return h.hexdigest()
    finally:
        os.close(fd)


def inventory(root):
    need(root.is_dir(), "inventory root must be a directory")
    result = {}
    for here, dirs, files in os.walk(root, followlinks=False, onerror=lambda error: (_ for _ in ()).throw(error)):
        for name in dirs:
            p = Path(here) / name
            need(not p.is_symlink() and p.is_dir(), "symlink or invalid directory in inventory")
        for name in files:
            p = Path(here) / name
            result[p.relative_to(root).as_posix()] = digest(p)
    need(result, "empty inventory")
    return dict(sorted(result.items()))


def pin_map(value, label):
    need(isinstance(value, dict) and value, label + " must be a nonempty object")
    for key, val in value.items():
        need(isinstance(key, str) and isinstance(val, str) and HASH.fullmatch(val),
             "invalid " + label + " hash")
        path = Path(key)
        need(not path.is_absolute() and ".." not in path.parts and str(path) == key,
             "invalid inventory name")
    return value


def disjoint(paths):
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            need(a != b and a not in b.parents and b not in a.parents,
                 "input, converter and output roots must be disjoint")


def run(args):
    need(sys.platform.startswith("linux"), "Linux required")
    model = clean_path(args.model_dir, "model")
    source = clean_path(args.llama_dir, "converter")
    output = clean_path(args.output_dir, "output")
    manifest_path = clean_path(args.manifest, "manifest")
    merge_path = clean_path(args.merge_receipt, "merge receipt")
    disjoint([model, source, output])
    need(output not in manifest_path.parents and output not in merge_path.parents,
         "manifest and merge receipt must be outside output")
    st = output.stat()
    need(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
         and stat.S_IMODE(st.st_mode) == 0o700 and not list(output.iterdir()),
         "output must be empty, owned by caller, mode 0700")
    need(HASH.fullmatch(args.manifest_sha256 or "") is not None, "invalid manifest SHA-256")
    need(digest(manifest_path) == args.manifest_sha256, "manifest SHA-256 mismatch")
    manifest = load_json(manifest_path.read_bytes())
    need(manifest["schema"] == "szl.r2-gguf-candidate-manifest/v1", "manifest schema mismatch")
    need(manifest["base"] == {"repo": BASE, "revision": BASE_REV}
         and manifest["adapter"] == {"repo": ADAPTER, "revision": ADAPTER_REV}
         and manifest["llama_cpp_revision_declared"] == LLAMA_REV, "candidate identity mismatch")
    need(HASH.fullmatch(manifest["merge_receipt_sha256"]) is not None
         and digest(merge_path) == manifest["merge_receipt_sha256"], "merge receipt hash mismatch")
    merge = load_json(merge_path.read_bytes())
    need(merge["schema"] == "szl.candidate-cpu-merge-diagnostic/v1"
         and merge["status"] == "CANDIDATE_CPU_MERGE_DIAGNOSTIC_PASS"
         and merge["signature_status"] == "UNSIGNED"
         and merge["base_repo_declared"] == BASE and merge["base_revision_declared"] == BASE_REV
         and merge["adapter_repo"] == ADAPTER and merge["adapter_revision"] == ADAPTER_REV,
         "merge receipt is not the specified candidate")
    model_hashes = inventory(model)
    source_hashes = inventory(source)
    need(model_hashes == pin_map(manifest["model_files_sha256"], "model inventory"),
         "model inventory mismatch")
    need(source_hashes == pin_map(manifest["llama_files_sha256"], "converter inventory"),
         "converter inventory mismatch")
    need("convert_hf_to_gguf.py" in source_hashes, "converter entrypoint missing")
    need({"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"}
         <= set(model_hashes), "required config, tokenizer or processor missing")
    need(any(k.endswith(".safetensors") for k in model_hashes), "merged safetensors missing")
    merge_outputs = pin_map(merge["output_sha256"], "merge outputs")
    need(all(k.startswith("model/") and model_hashes.get(k[6:]) == v
             for k, v in merge_outputs.items()), "staged model differs from merge receipt")
    need(all(not k.endswith(".safetensors") or "model/" + k in merge_outputs
             for k in model_hashes), "extra safetensors not covered by merge receipt")
    need("model/config.json" in merge_outputs, "merge receipt lacks model config")
    config = load_json((model / "config.json").read_bytes())
    need(config.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
         and isinstance(config.get("vision_config"), dict), "multimodal Qwen3.5 config required")
    need(platform.python_version() == manifest["python_version"], "Python version mismatch")
    executable = Path(sys.executable)
    need(executable.is_absolute(), "Python executable must be absolute")
    executable_target = clean_path(os.path.realpath(executable), "Python executable target")
    need(digest(executable_target) == manifest["python_executable_sha256"], "Python executable hash mismatch")
    installed = {}
    for distribution in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        need(name not in installed, "duplicate installed distribution")
        installed[name] = distribution.version
    need(installed == manifest["distributions"], "installed distribution versions mismatch")
    expected = manifest["expected_outputs_sha256"]
    need(isinstance(expected, dict) and set(expected) == {"text.gguf", "mmproj.gguf"}
         and all(v is None or isinstance(v, str) and HASH.fullmatch(v) for v in expected.values()),
         "expected outputs must be hashes or null")
    need(all(v is None for v in expected.values()) or all(v is not None for v in expected.values()),
         "pin both output hashes or leave both unknown")
    need(args.timeout_seconds > 0 and args.timeout_seconds <= 86400, "invalid timeout")
    receipt = {
        "schema": "szl.r2-gguf-candidate-diagnostic/v1", "status": "FAILED",
        "signature_status": "UNSIGNED", "diagnostic_only": True,
        "production_ready": False, "publication_eligible": False,
        "base_declared": manifest["base"], "adapter_declared": manifest["adapter"],
        "llama_cpp_revision_declared": LLAMA_REV,
        "manifest_sha256": args.manifest_sha256,
        "merge_receipt_sha256": manifest["merge_receipt_sha256"],
        "model_files_sha256": model_hashes, "llama_files_sha256": source_hashes,
        "python_executable_sha256": manifest["python_executable_sha256"],
        "python_version": manifest["python_version"], "distributions": installed,
        "expected_outputs_sha256": expected, "actual_outputs_sha256": {},
        "outtype": "f16", "utc_started": datetime.now(timezone.utc).isoformat(),
        "note": "Operator-supplied pins and unsigned merge receipt do not independently prove provenance."
    }
    os.mkdir(output / "tmp", 0o700)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(output / "tmp"),
           "TMPDIR": str(output / "tmp"), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "LC_ALL": "C.UTF-8"}
    commands = []
    try:
        for name, extra in (("text.gguf", []), ("mmproj.gguf", ["--mmproj"])):
            destination = output / name
            need(not destination.exists() and not destination.is_symlink(), "output already exists")
            command = [str(executable), "-B", "-s", str(source / "convert_hf_to_gguf.py"),
                       str(model), "--outtype", "f16", "--outfile", str(destination)] + extra
            commands.append(command)
            with (output / (name + ".log")).open("xb") as log:
                completed = subprocess.run(command, cwd=str(output), env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           timeout=args.timeout_seconds, check=False)
            need(completed.returncode == 0, "converter failed for " + name)
            need(destination.is_file() and destination.stat().st_size > 0, "missing or empty output")
            receipt["actual_outputs_sha256"][name] = digest(destination)
            need(expected[name] is None or expected[name] == receipt["actual_outputs_sha256"][name],
                 "output hash mismatch: " + name)
        need(all(digest(output / name) == value
                 for name, value in receipt["actual_outputs_sha256"].items()),
             "output changed during conversion")
        need(inventory(model) == model_hashes and inventory(source) == source_hashes,
             "input or converter changed during conversion")
        need(digest(merge_path) == manifest["merge_receipt_sha256"]
             and digest(manifest_path) == args.manifest_sha256, "receipt or manifest changed")
        receipt["status"] = ("CANDIDATE_CONVERSION_REPLAY_HASH_MATCH"
                             if expected["text.gguf"] else "CANDIDATE_CONVERSION_HASHES_RECORDED")
    except Exception as exc:
        receipt["error"] = type(exc).__name__ + ": " + str(exc)
    receipt["commands"] = commands
    receipt["utc_finished"] = datetime.now(timezone.utc).isoformat()
    with (output / "diagnostic-receipt.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return 0 if receipt["status"] != "FAILED" else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "llama-dir", "output-dir", "manifest", "manifest-sha256", "merge-receipt"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--timeout-seconds", type=int, required=True)
    args = p.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print("FAIL_CLOSED: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
