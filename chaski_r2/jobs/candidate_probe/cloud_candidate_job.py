#!/usr/bin/env python3
"""
Review-only R2 candidate diagnostic; NOT RUN by adding this file to Forge.

Plan: one dedicated Linux x86_64 CPU container, Python 3.12.8, two CPU cores,
at least 24 GiB RAM and a private 30 GiB hard-quota ephemeral scratch volume
with at least 20 GiB free before start. The supervisor must enforce a 90-minute
wall limit, memory/CPU/disk limits and egress controls; no host/shared mounts,
service account, tokens, proxy, buckets, serving or publication. Retain scratch
and cloud job logs until the operator explicitly disposes of the ephemeral job.
This writes substantially more than 1 GB in cloud storage.

Image plan: prebuild and pin an immutable image digest and a hash-locked wheel
set outside this job. Direct candidate merge pins: torch 2.14.1+cpu,
transformers 5.18.0, peft 0.21.1, safetensors 0.8.0, accelerate 1.15.0.
Also lock numpy, sentencepiece, protobuf and all transitive packages needed by
the pinned llama.cpp converter. The converter's upstream requirements specify
transformers 4.57.6, whereas the prior merge diagnostic used 5.18.0; combined
compatibility is UNTESTED. Do not silently change either pin. No pip installation
is performed here. The runtime lock must enumerate every installed distribution,
the Python executable target SHA-256, and externally attested image digest.
This script checks version inventory and executable bytes, not wheel contents,
shared libraries, image identity or the supervisor's enforcement.

Before scheduling, independently obtain and review the SHA-256 of the exact
GitHub llama.cpp source tarball at the immutable URL below, and create/review
the runtime lock described in parse_lock(). Convey their hashes separately.
Runtime lock JSON example (fill with independently established values):
  {"schema": "szl.r2-runtime-lock/v1",
   "image_digest_declared": "sha256:<64 lowercase hex>",
   "python_version": "3.12.8", "python_executable_sha256": "<64 lowercase hex>",
   "distributions": {"torch": "2.14.1+cpu", "...": "<all packages and versions>"}}
The ellipsis is a placeholder, not a usable lock. The image digest must be
verified by the cloud supervisor; a string in this lock does not verify it.

Example after review, from the pinned image and an exclusive empty scratch:
  python -I -B cloud_candidate_job.py --scratch /absolute/private-scratch \
    --runtime-lock /absolute/reviewed-lock.json --runtime-lock-sha256 PIN \
    --llama-archive-sha256 PIN --confirm-isolated-cloud-policy
Logs, metadata, receipts and model files remain in scratch; they are ephemeral.
The supervisor must supply the deny-all handshake described below.

This job verifies those pins and refuses unexpected HTTPS redirect hosts. Egress
must be restricted independently by the cloud supervisor to the HTTPS host
allowlist below during acquisition and denied during merge/conversion; offline
environment variables alone do not enforce network isolation. Do not run unless
the isolated supervisor provides this phased network policy. A refused redirect
or denied network is a stop, never an invitation to broaden access ad hoc.

This is a candidate conversion experiment, not the missing historical artifact,
an evaluation, a release, or production evidence. No output is published.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import resource
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER = "SZLHOLDINGS/chaski-r2"
ADAPTER_REV = "661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd"
FORGE_MERGE = "4672786cbde1cdac60b21128df46065e2447b819"
FORGE_LAUNCHER = "b2b24088c9270c3df9396899a8abe71c7bad3ca8"
LLAMA = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
BASE_WEIGHT = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
BASE_CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
ADAPTER_WEIGHT = "6f12981ea5df5e22d3493eefb20d75db75c1c88961ba6621a35af09edd0cdde6"
ADAPTER_CONFIG = "d36472a3100231dfdf0c4aa16d3a80cb8ab53c86af33a15172b06f9d9a313193"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
GUARD = "ad2cb8334cddf28782dc3d858d9ccfd5f0de7f892bc02b4447b7180fab525cd2"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DIRECT = {"torch": "2.14.1+cpu", "transformers": "5.18.0", "peft": "0.21.1",
          "safetensors": "0.8.0", "accelerate": "1.15.0"}
HOSTS = frozenset({"huggingface.co", "cas-bridge.xethub.hf.co",
                   "cdn-lfs.huggingface.co", "cdn-lfs-us-1.hf.co",
                   "us.aws.cdn.hf.co", "raw.githubusercontent.com",
                   "codeload.github.com"})
SIDECARS = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
            "video_preprocessor_config.json", "chat_template.jinja", "vocab.json", "merges.txt")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read_json(data):
    return json.loads(data, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("invalid JSON constant")))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_blob(path):
    size = path.stat().st_size
    h = hashlib.sha1(("blob %d\0" % size).encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def allowed(url):
    u = urllib.parse.urlsplit(url)
    require(u.scheme == "https" and u.hostname in HOSTS and u.port in (None, 443)
            and u.username is None and u.password is None, "blocked URL or redirect")


class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), RestrictedRedirect())


def fetch(url, path, cap):
    allowed(url)
    request = urllib.request.Request(url, headers={"User-Agent": "szl-r2-candidate-diagnostic/1",
                                                    "Accept-Encoding": "identity"})
    total = 0
    with OPENER.open(request, timeout=90) as response, path.open("xb") as out:
        allowed(response.geturl())
        while True:
            part = response.read(1024 * 1024)
            if not part:
                break
            total += len(part)
            require(total <= cap, "download exceeds cap: " + path.name)
            out.write(part)
    print("acquired", path.name, total, "bytes", flush=True)


def json_to(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def checked_copy(src, dest, expected):
    require(src.is_file() and not src.is_symlink(), "copy source is not a regular file")
    require(sha256(src) == expected, "copy source hash mismatch: " + src.name)
    with src.open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out, length=1024 * 1024)
    require(dest.stat().st_nlink == 1 and sha256(dest) == expected, "copy mismatch")


def inventory(root):
    result = {}
    for directory, dirs, files in os.walk(root, followlinks=False,
                                          onerror=lambda e: (_ for _ in ()).throw(e)):
        for name in dirs:
            require(not (Path(directory) / name).is_symlink(), "symlinked directory")
        for name in files:
            path = Path(directory) / name
            st = path.lstat()
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "invalid inventory file")
            result[path.relative_to(root).as_posix()] = sha256(path)
    require(result, "empty inventory")
    return dict(sorted(result.items()))


def parse_lock(path, expected):
    require(HEX64.fullmatch(expected or "") and sha256(path) == expected, "runtime lock hash mismatch")
    lock = read_json(path.read_bytes())
    require(lock["schema"] == "szl.r2-runtime-lock/v1", "runtime lock schema")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", lock["image_digest_declared"]),
            "image digest must be an exact OCI sha256 digest")
    require(lock["python_version"] == platform.python_version() == "3.12.8", "Python mismatch")
    target = Path(os.path.realpath(sys.executable))
    require(sha256(target) == lock["python_executable_sha256"], "Python executable mismatch")
    installed = {}
    for dist in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        require(name not in installed, "duplicate distribution")
        installed[name] = dist.version
    require(installed == lock["distributions"], "distribution inventory mismatch")
    require(all(installed.get(k) == v for k, v in DIRECT.items()), "merge dependency pins mismatch")
    require(all(name in installed for name in ("numpy", "sentencepiece", "protobuf")),
            "converter dependencies missing")
    return lock, installed


def stage_hf(repo, revision, names, destination, metadata_path):
    root = "https://huggingface.co/"
    fetch(root + "api/models/" + repo + "/revision/" + revision + "?blobs=true",
          metadata_path, 4 * 1024 * 1024)
    metadata = read_json(metadata_path.read_bytes())
    require(metadata.get("sha") == revision, "Hub metadata revision mismatch")
    entries = {}
    for item in metadata["siblings"]:
        name = item["rfilename"]
        require(isinstance(name, str) and name not in entries,
                "duplicate or invalid Hub sibling filename")
        entries[name] = item
    require(all(name in entries for name in names), "required file absent in pinned revision")
    result = {}
    for name, local, known_sha, cap in names.values():
        entry = entries[name]
        path = destination / local
        url = root + repo + "/resolve/" + revision + "/" + urllib.parse.quote(name, safe="")
        fetch(url, path, cap)
        require(isinstance(entry.get("size"), int) and path.stat().st_size == entry["size"],
                "Hub file size mismatch: " + name)
        lfs = entry.get("lfs")
        if lfs:
            expected = lfs.get("sha256")
            require(isinstance(expected, str) and HEX64.fullmatch(expected)
                    and sha256(path) == expected, "Hub LFS digest mismatch: " + name)
            verification = "hub_revision_lfs_sha256"
        else:
            expected = entry.get("blobId")
            require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{40}", expected)
                    and git_blob(path) == expected, "Hub Git blob mismatch: " + name)
            verification = "hub_revision_git_blob"
        actual = sha256(path)
        require(known_sha is None or actual == known_sha, "independent known digest mismatch: " + name)
        result[name] = {"sha256": actual, "hub_object": expected, "verification": verification}
    return result


def source_file(revision, path, blob, dest):
    url = "https://raw.githubusercontent.com/szl-holdings/szl-forge/" + revision + "/" + path
    fetch(url, dest, 256 * 1024)
    require(git_blob(dest) == blob, "Forge source blob mismatch")
    return sha256(dest)


def extract_llama(archive, target):
    # Extract only converter inputs, never links, devices or paths outside target.
    total = 0
    seen = set()
    prefixes = ("conversion/", "gguf-py/")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts and path.parts,
                    "unsafe archive path")
            if len(path.parts) == 1:
                require(member.isdir(), "unsafe archive root")
                continue
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            if relative != "convert_hf_to_gguf.py" and not relative.startswith(prefixes):
                continue
            if member.isdir():
                continue
            require(member.isfile() and relative not in seen, "link, special or duplicate archive entry")
            seen.add(relative)
            total += member.size
            require(total <= 1024 * 1024 * 1024, "unpacked converter exceeds limit")
            output = target.joinpath(*PurePosixPath(relative).parts)
            output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            data = tar.extractfile(member)
            require(data is not None, "archive entry unreadable")
            with data, output.open("xb") as dest:
                shutil.copyfileobj(data, dest, length=1024 * 1024)
    require("convert_hf_to_gguf.py" in seen
            and any(x.startswith("conversion/") for x in seen)
            and any(x.startswith("gguf-py/") for x in seen), "incomplete converter tree")


def run_logged(argv, log, timeout, env):
    with log.open("xb") as output:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, env=env, timeout=timeout, check=False)
    require(result.returncode == 0, "subprocess failed: " + log.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", required=True, help="existing empty exclusive ephemeral directory")
    p.add_argument("--runtime-lock", required=True)
    p.add_argument("--runtime-lock-sha256", required=True)
    p.add_argument("--llama-archive-sha256", required=True)
    p.add_argument("--confirm-isolated-cloud-policy", action="store_true",
                   help="supervisor enforces hard limits and phased egress; not verified by script")
    a = p.parse_args()
    require(a.confirm_isolated_cloud_policy, "isolated cloud policy must be confirmed")
    require(sys.platform.startswith("linux") and platform.machine() == "x86_64", "Linux x86_64 required")
    require(sys.flags.isolated == 1, "start the job with Python -I")
    require(HEX64.fullmatch(a.llama_archive_sha256 or ""), "llama archive pin required")
    scratch = Path(a.scratch)
    require(scratch.is_absolute() and str(scratch) == os.path.realpath(scratch), "scratch must be absolute without symlinks")
    st = scratch.stat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
            and stat.S_IMODE(st.st_mode) == 0o700 and not list(scratch.iterdir()), "scratch must be empty, owned, 0700")
    require(shutil.disk_usage(scratch).free >= 20 * 1024**3, "less than 20 GiB free")
    require(hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) >= 2, "two CPUs required")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_FSIZE, (6 * 1024**3, 6 * 1024**3))
    lock_path = Path(a.runtime_lock)
    require(lock_path.is_absolute() and lock_path.is_file() and scratch not in lock_path.parents,
            "runtime lock must be an external file")
    lock, installed = parse_lock(lock_path, a.runtime_lock_sha256)
    for name in ("base", "adapter", "source", "sidecars", "merge", "staged", "converter", "gguf", "logs"):
        (scratch / name).mkdir(mode=0o700)
    logs = scratch / "logs"
    evidence = {"schema": "szl.r2-cloud-diagnostic-plan/v1", "ephemeral": True,
                "publication_eligible": False, "production_ready": False,
                "historical_artifact_recovered": False, "signed": False,
                "job_script_sha256": sha256(Path(__file__).resolve()),
                "runtime_lock_sha256": a.runtime_lock_sha256,
                "image_digest_declared_not_verified": lock["image_digest_declared"],
                "llama_archive_sha256": a.llama_archive_sha256,
                "limitations": ["Hub metadata and contents share a provider; no independent sidecar signature.",
                                "Forge commit/blob pins and source archive hash are not signatures.",
                                "Supervisor must enforce quota, egress and immutable inputs.",
                                "Runtime image identity, wheels, OS and libraries are not attested here.",
                                "Converter and merge dependency compatibility is untested.",
                                "Output hashes have no prior expected values."]}
    print("EPHEMERAL_CANDIDATE_NO_PUBLICATION", str(scratch), flush=True)
    started = time.monotonic()
    try:
        sources = scratch / "source"
        sources_hash = {}
        for name, rev, remote, blob in (
            ("cpu_merge_probe.py", FORGE_MERGE, "chaski_r2/jobs/candidate_probe/cpu_merge_probe.py", "a03df15da00b51100b5668d852d5ccd74982d368"),
            ("cpu_attachment_probe.py", FORGE_MERGE, "chaski_r2/jobs/candidate_probe/cpu_attachment_probe.py", "9f2dd337f745a74b71bf53a60a674ca90a9a4036"),
            ("guard.py", FORGE_MERGE, "chaski/adapter_guard.py", "6ab01342b31fc5fc0da6eafde67f337a582f3a98"),
            ("gguf_candidate.py", FORGE_LAUNCHER, "chaski_r2/jobs/candidate_probe/gguf_candidate.py", "c7de7b471894659b3f6a3f15e992ce3536175239")):
            sources_hash[name] = source_file(rev, remote, blob, sources / name)
        require(sources_hash["guard.py"] == GUARD, "guard SHA-256 mismatch")
        base_names = {
            "config.json": ("config.json", "config.json", BASE_CONFIG, 1024**2),
            "model.safetensors-00001-of-00001.safetensors":
                ("model.safetensors-00001-of-00001.safetensors", "model.safetensors", BASE_WEIGHT, 1800 * 1024**2)}
        evidence["base_acquisition"] = stage_hf(BASE, BASE_REV, base_names, scratch / "base", scratch / "base-metadata.json")
        adapter_names = {
            "adapter_config.json": ("adapter_config.json", "adapter_config.json", ADAPTER_CONFIG, 1024**2),
            "adapter_model.safetensors": ("adapter_model.safetensors", "adapter_model.safetensors", ADAPTER_WEIGHT, 64 * 1024**2)}
        evidence["adapter_acquisition"] = stage_hf(ADAPTER, ADAPTER_REV, adapter_names, scratch / "adapter", scratch / "adapter-metadata.json")
        side_names = {name: (name, name, TOKENIZER if name == "tokenizer.json" else None, 32 * 1024**2)
                      for name in SIDECARS}
        evidence["sidecar_acquisition"] = stage_hf(BASE, BASE_REV, side_names, scratch / "sidecars", scratch / "sidecar-metadata.json")
        evidence["forge_source_sha256"] = sources_hash
        tarball = scratch / "llama-source.tar.gz"
        fetch("https://codeload.github.com/ggml-org/llama.cpp/tar.gz/" + LLAMA, tarball, 512 * 1024**2)
        require(sha256(tarball) == a.llama_archive_sha256, "llama source archive hash mismatch")
        extract_llama(tarball, scratch / "converter")
        # Supervisor must now deny network egress to this job before proceeding.
        # The sentinel is an operator/supervisor handshake, not proof of firewall state.
        print("ACQUISITION_COMPLETE: supervisor must deny all egress; create scratch/EGRESS_DISABLED after enforcement", flush=True)
        deadline = time.monotonic() + 300
        sentinel = scratch / "EGRESS_DISABLED"
        while not sentinel.exists() and time.monotonic() < deadline:
            time.sleep(1)
        require(sentinel.is_file() and not sentinel.is_symlink()
                and sentinel.read_text(encoding="ascii") == "deny-all\n", "missing egress-denied handshake")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(scratch), "TMPDIR": str(scratch),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2", "LC_ALL": "C.UTF-8"}
        cmd = [sys.executable, "-B", "-I", str(sources / "cpu_merge_probe.py"),
               "--base-dir", str(scratch / "base"), "--adapter-dir", str(scratch / "adapter"),
               "--output-dir", str(scratch / "merge"), "--forge-guard", str(sources / "guard.py"),
               "--base-config-sha256", BASE_CONFIG, "--python-version", "3.12.8"]
        for name in ("torch", "transformers", "peft", "safetensors", "accelerate"):
            cmd += ["--" + name + "-version", DIRECT[name]]
        run_logged(cmd, logs / "merge.log", 1800, env)
        receipt = scratch / "merge" / "receipt.json"
        merged = read_json(receipt.read_bytes())
        require(merged["status"] == "CANDIDATE_CPU_MERGE_DIAGNOSTIC_PASS", "merge diagnostic did not pass")
        receipt_hash = sha256(receipt)
        checked_copy(receipt, scratch / "merge-receipt-single-link.json", receipt_hash)
        for name, expected in merged["output_sha256"].items():
            require(name.startswith("model/") and "/" not in name[6:], "unexpected merge output path")
            checked_copy(scratch / "merge" / name, scratch / "staged" / name[6:], expected)
        for name in SIDECARS:
            checked_copy(scratch / "sidecars" / name, scratch / "staged" / name,
                         evidence["sidecar_acquisition"][name]["sha256"])
        model_hashes = inventory(scratch / "staged")
        converter_hashes = inventory(scratch / "converter")
        manifest = {"schema": "szl.r2-gguf-candidate-manifest/v1",
                    "base": {"repo": BASE, "revision": BASE_REV},
                    "adapter": {"repo": ADAPTER, "revision": ADAPTER_REV},
                    "llama_cpp_revision_declared": LLAMA,
                    "merge_receipt_sha256": receipt_hash, "model_files_sha256": model_hashes,
                    "llama_files_sha256": converter_hashes, "python_version": platform.python_version(),
                    "python_executable_sha256": sha256(Path(os.path.realpath(sys.executable))),
                    "distributions": installed, "expected_outputs_sha256": {"text.gguf": None, "mmproj.gguf": None}}
        manifest_path = scratch / "manifest.json"
        json_to(manifest_path, manifest)
        evidence["manifest_sha256"] = sha256(manifest_path)
        evidence["source_inventory_note"] = "Selected converter subtree extracted from pinned tarball; all staged file hashes recorded, not independently signed."
        json_to(scratch / "acquisition-evidence.json", evidence)
        # Exclusive private scratch is assumed. Mode bits discourage accidental writes;
        # the supervisor must independently enforce immutable staging during conversion.
        for root in (scratch / "staged", scratch / "converter"):
            for directory, dirs, files in os.walk(root, topdown=False):
                for file in files:
                    (Path(directory) / file).chmod(0o400)
                Path(directory).chmod(0o500)
        cmd = [sys.executable, "-B", "-s", str(sources / "gguf_candidate.py"),
               "--model-dir", str(scratch / "staged"), "--llama-dir", str(scratch / "converter"),
               "--output-dir", str(scratch / "gguf"),
               "--manifest", str(manifest_path), "--manifest-sha256", evidence["manifest_sha256"],
               "--merge-receipt", str(scratch / "merge-receipt-single-link.json"),
               "--timeout-seconds", "1200"]
        run_logged(cmd, logs / "launcher.log", 2700, env)
        status = {"status": "CANDIDATE_ONLY_COMPLETED", "diagnostic_only": True,
                  "publication_eligible": False, "production_ready": False,
                  "artifacts": "ephemeral private scratch", "elapsed_seconds": round(time.monotonic() - started, 3)}
        json_to(scratch / "job-status.json", status)
        print(json.dumps(status, sort_keys=True), flush=True)
    except Exception as exc:
        status = {"status": "FAILED", "diagnostic_only": True, "publication_eligible": False,
                  "reason": type(exc).__name__ + ": " + str(exc),
                  "artifacts": "ephemeral private scratch; preserve partial outputs and logs"}
        json_to(scratch / "job-status.json", status)
        print(json.dumps(status, sort_keys=True), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
