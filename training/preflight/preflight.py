"""Non-executing training preflight: verify everything BEFORE any GPU runs.

A preflight that cannot train, push, or write to the Hub. It only READS and
REJECTS. A wave that has not passed preflight must not start.

Checks (all fail-closed, typed):
  1. destination inventory: reject known conflicting artifacts or an
     unrecognized non-empty destination at the observed target revision.
     This inventory does not establish architecture or authorize publication.
  2. target identity: the resolved Hub repo id must equal the requested one.
  3. immutable model pin: student and teacher reads use the configured commit,
     and the resolved sha must be that commit. The default branch is not a pin.
  4. dataset pin: the dataset read uses the configured commit, and that commit
     must contain data files. Latest default-branch metadata is not a pin.
  5. root adapter_model.safetensors: verify bytes, digest and tensor spans.
  6. approved use: the config must carry the wave's honesty contract fields.

The shared launch contract runs before any Hub read. A config that fails
rights, pins, holdout separation, or the 32-example floor never reaches the
network. This process still cannot train or write to the Hub.

Usage:
  python preflight.py --config training/w29/forge-v3.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re


class PreflightError(ValueError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def fail(code: str, detail: str = "") -> None:
    raise PreflightError(code, detail)


def _contract():
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "launch_contract.py"))
    spec = importlib.util.spec_from_file_location("szl_launch_contract", path)
    if spec is None or spec.loader is None:
        fail("LAUNCH_CONFIG_UNREADABLE", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hf_api():
    if not os.environ.get("HF_TOKEN"):
        fail("PREFLIGHT_NO_TOKEN", "HF_TOKEN is not set")
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def check_artifact_family(api, target_repo: str, revision: str) -> dict:
    """Check the inventory at exactly the target revision we resolved."""
    try:
        files = list(api.list_repo_files(target_repo, repo_type="model", revision=revision))
    except Exception as e:
        fail("PREFLIGHT_TARGET_UNREADABLE", f"{target_repo}: {e}")
    if not all(isinstance(name, str) and name.strip() for name in files):
        fail("PREFLIGHT_TARGET_UNREADABLE", target_repo)
    # non-causal artifacts that must NEVER receive a merged LM checkpoint
    non_lm_markers = [f for f in files if f.lower().endswith(".npz")]
    if non_lm_markers:
        fail("PREFLIGHT_NON_LM_TARGET",
             f"{target_repo} carries fixture/kernel artifacts {non_lm_markers[:3]}; "
             "pushing a merged causal-LM checkpoint would overwrite them")
    has_config = "config.json" in files
    empty = not [f for f in files if f not in (".gitattributes", "README.md")]
    if not empty and not has_config:
        fail("PREFLIGHT_NON_LM_TARGET", f"{target_repo} has files but no config.json")
    return {"target_repo": target_repo, "files": len(files), "revision": revision,
            "has_config": has_config, "empty": empty}


def check_target_identity(api, requested: str) -> str:
    """The Hub must resolve the destination to exactly the requested identity."""
    try:
        info = api.repo_info(requested, repo_type="model")
        resolved = getattr(info, "id", None)
    except Exception as e:
        fail("PREFLIGHT_TARGET_UNREADABLE", f"{requested}: {e}")
    if not requested.strip() or resolved != requested:
        fail("PREFLIGHT_TARGET_MISMATCH",
             f"requested {requested} but provider resolved {resolved}")
    return _require_configured_revision(
        getattr(info, "sha", None), "PREFLIGHT_TARGET_PIN_MISMATCH", requested
    )


def _require_configured_revision(revision: object, code: str, label: str) -> str:
    pattern = _contract().IMMUTABLE_REVISION
    if not isinstance(revision, str) or pattern.fullmatch(revision) is None:
        fail(code, f"{label} revision is not the configured immutable commit")
    return revision


def _weight_listing(files: set[str]) -> bool:
    """Recognize conventional Transformers or PEFT files, without loading them."""
    if {"model.safetensors", "pytorch_model.bin"} & files:
        return True
    if "adapter_config.json" in files and {"adapter_model.safetensors", "adapter_model.bin"} & files:
        return True
    for stem, extension in (("model", "safetensors"), ("pytorch_model", "bin")):
        if f"{stem}.{extension}.index.json" not in files:
            continue
        shard = re.compile(rf"{stem}-([0-9]{{5}})-of-([0-9]{{5}})\.{extension}")
        parts = [m.groups() for name in files if (m := shard.fullmatch(name))]
        if not parts or any(int(total) != len(parts) for _, total in parts):
            continue
        if {int(index) for index, _ in parts} == set(range(1, len(parts) + 1)):
            return True
    return False


def _adapter_verifier():
    path = os.path.join(os.path.dirname(__file__), "adapter_integrity.py")
    spec = importlib.util.spec_from_file_location("szl_adapter_integrity", path)
    if spec is None or spec.loader is None:
        raise ValueError("adapter verifier unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _open_adapter(api, model_id, revision, filename):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=api.token, endpoint=api.endpoint, skip_instance_cache=True)
    return fs.open(f"{model_id}/{filename}", "rb", revision=revision, block_size=0, cache_type="none")


def _check_adapter(api, model_id, revision, siblings, names, code):
    """Bind the independent byte check to the model_info response at this pin."""
    filename = "adapter_model.safetensors"
    if names.count(filename) != 1 or names.count("adapter_config.json") != 1:
        fail(code, "ambiguous or incomplete root adapter")
    entry = siblings[names.index(filename)]
    size = getattr(entry, "size", None)
    lfs = getattr(entry, "lfs", None)
    digest = getattr(lfs, "sha256", None)
    lfs_size = getattr(lfs, "size", None)
    if (type(size) is not int or type(lfs_size) is not int or size != lfs_size
            or not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
        fail(code, "adapter length or SHA-256 metadata missing or inconsistent")
    try:
        verifier = _adapter_verifier()
        if not 10 < size <= verifier.MAX_BYTES:
            fail(code, "adapter size outside the supported range")
        with _open_adapter(api, model_id, revision, filename) as stream:
            result = verifier.verify_stream(stream, size, digest)
    except PreflightError:
        raise
    except Exception:
        # Provider exceptions may contain temporary URLs. Keep diagnostics bounded.
        fail(code, "could not verify the complete pinned adapter and tensor layout")
    return {"path": filename, **result}


def check_model_pin(api, model_id: str, revision: str, *, missing_code: str, mismatch_code: str,
                    weights_code: str) -> dict:
    """Read the configured commit. A bare repo read returns the default branch."""
    revision = _require_configured_revision(revision, mismatch_code, model_id)
    try:
        info = api.model_info(model_id, revision=revision, files_metadata=True)
    except Exception as e:
        fail(missing_code, f"{model_id}@{revision}: {e}")
    resolved = getattr(info, "sha", None)
    if getattr(info, "id", None) != model_id or resolved != revision:
        fail(mismatch_code, f"could not confirm {model_id}@{revision}")
    siblings = getattr(info, "siblings", None)
    if not isinstance(siblings, (list, tuple)):
        fail(weights_code, f"{model_id}@{revision} has no file listing")
    names = [getattr(item, "rfilename", None) for item in siblings]
    if not all(isinstance(name, str) for name in names) or not _weight_listing(set(names)):
        fail(weights_code, f"{model_id}@{revision} has no complete supported weight listing")
    result = {"model": model_id, "sha": resolved, "revision": revision}
    if "adapter_model.safetensors" in names:
        code = weights_code.removesuffix("_NO_WEIGHTS") + "_ADAPTER_INTEGRITY"
        result["adapter"] = _check_adapter(api, model_id, revision, siblings, names, code)
    return result


def check_student_pin(api, model_id: str, revision: str) -> dict:
    """Shared student check for full preflight and direct trainer launches."""
    return check_model_pin(
        api, model_id, revision,
        missing_code="PREFLIGHT_MODEL_UNREADABLE",
        mismatch_code="PREFLIGHT_MODEL_PIN_MISMATCH",
        weights_code="PREFLIGHT_MODEL_NO_WEIGHTS",
    )


def check_dataset(api, dataset_id: str, revision: str) -> dict:
    """Read dataset files at the configured commit, not at the default branch."""
    revision = _require_configured_revision(revision, "PREFLIGHT_DATASET_PIN_MISMATCH", dataset_id)
    try:
        info = api.dataset_info(dataset_id, revision=revision, files_metadata=False)
        siblings = getattr(info, "siblings", None) or []
        files = [s.rfilename for s in siblings]
    except PreflightError:
        raise
    except Exception as e:
        fail("PREFLIGHT_DATASET_UNREADABLE", f"{dataset_id}@{revision}: {e}")
    resolved = getattr(info, "sha", None)
    if getattr(info, "id", None) != dataset_id or resolved != revision:
        fail(
            "PREFLIGHT_DATASET_PIN_MISMATCH",
            f"could not confirm {dataset_id}@{revision}",
        )
    metadata = {
        "config.json", "dataset_info.json", "dataset_infos.json", "state.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "generation_config.json", "adapter_config.json", "package.json",
    }
    has_data = any(
        isinstance(name, str) and name.endswith((".jsonl", ".json", ".parquet"))
        and name.rsplit("/", 1)[-1].lower() not in metadata
        for name in files
    )
    if not has_data:
        fail("PREFLIGHT_DATASET_NO_DATA", f"{dataset_id}@{revision} has no data files")
    return {"dataset": dataset_id, "sha": resolved, "revision": revision, "files": len(files)}


def run_preflight(config_path: str) -> dict:
    decision = _contract().evaluate_path(config_path)
    if not decision["ok"]:
        fail("LAUNCH_CONTRACT_REJECTED", ",".join(decision["codes"]))
    cfg = decision["config"]
    target_repo = cfg.get("target_repo")
    if not isinstance(target_repo, str) or not target_repo:
        fail("PREFLIGHT_CONFIG_MISSING_FIELD", "target_repo")
    if decision["kind"] == "sft" and cfg.get("method") not in ("qlora", "lora16"):
        fail("PREFLIGHT_METHOD_NOT_TRAINABLE",
             f"method {cfg.get('method')!r} is not a runnable SFT method")
    api = hf_api()
    revision = check_target_identity(api, target_repo)
    family = check_artifact_family(api, target_repo, revision)
    model_pin = check_student_pin(api, decision["student_id"], decision["student_revision"])
    dataset_pin = check_dataset(api, decision["dataset_id"], decision["dataset_revision"])
    teacher_pin = None
    if decision["kind"] == "distill":
        teacher_pin = check_model_pin(
            api,
            decision["teacher_id"],
            decision["teacher_revision"],
            missing_code="PREFLIGHT_TEACHER_UNREADABLE",
            mismatch_code="PREFLIGHT_TEACHER_PIN_MISMATCH",
            weights_code="PREFLIGHT_TEACHER_NO_WEIGHTS",
        )
    return {
        "schema": "szl.forge.preflight/v1",
        "config": config_path,
        "target": family,
        "base_model_pin": model_pin,
        "dataset_pins": [dataset_pin],
        "teacher_pin": teacher_pin,
        "accepted_examples": decision["accepted_examples"],
        "verdict": "PASS",
        "truth_label": "MEASURED_PREFLIGHT",
        "training_started": False,
        "hub_write": False,
        "model_loaded": False,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    try:
        report = run_preflight(args.config)
    except PreflightError as e:
        print(json.dumps({"schema": "szl.forge.preflight/v1",
                          "verdict": "REJECT", "code": e.code,
                          "error": str(e)}, indent=2))
        raise SystemExit(1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
