# SPDX-License-Identifier: Apache-2.0
"""Deterministic training preflight record (szl.forge.preflight/v1).

A preflight record pins everything a run would use: approved base and tokenizer
revisions, the dataset recipe binding with its admitted revisions and frozen
held-out commitments, config digest, seed, the resource REQUEST, the checkpoint
plan, the evaluation plan and adapter requirements. Its best outcome is
ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW. It launches nothing, allocates nothing
and reads no dataset: held-out and sealed content appears only as commitments.

It adds to ``training/launch_contract.py`` (whose denied-dataset list and
trainable methods are reused, unchanged) the pins that contract does not carry:
tokenizer revision, resource request, checkpoint plan and evaluation plan.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

SCHEMA = "szl.forge.preflight/v1"
BINDING_SCHEMA = "szl.recipe-binding/v1"
QUEUE_ROLES_SCHEDULABLE = ("TRAINED_ARTIFACT_CANDIDATE", "ADAPTER")
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
SHA40 = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SLUG = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")

# Fixed priority order. The first reason present decides the single next action.
NEXT_ACTIONS = (
    ("QUEUE_ROW_NOT_SCHEDULABLE",
     "Stop. The readiness queue does not list this revision as trainable. Resolve its role "
     "first."),
    ("BASE_REVISION_NOT_PINNED", "Pin the base model to a repository id and a 40-hex commit."),
    ("BASE_NOT_APPROVED",
     "Obtain approval of this exact base revision and record the approval evidence digest."),
    ("TOKENIZER_REVISION_NOT_PINNED",
     "Pin the tokenizer to a repository id and a 40-hex commit."),
    ("CODE_COMMIT_NOT_PINNED", "Pin the trainer code to a repository and a 40-hex commit."),
    ("DATASET_BINDING_MISSING",
     "Bind the recipe to admitted dataset revisions and held-out commitments first."),
    ("DATASET_BINDING_INVALID",
     "Stop. The dataset binding does not verify. Rebuild it from the dataset manifest."),
    ("DATASET_DENIED",
     "Stop. The binding names a dataset the launch contract refuses. Remove it."),
    ("HELDOUT_COMMITMENT_MISMATCH",
     "Stop. The evaluation plan names a held-out commitment the binding does not contain."),
    ("CONFIG_DIGEST_MISSING", "Record the SHA-256 of the exact training config bytes."),
    ("SEED_MISSING", "Record the integer seed."),
    ("RESOURCE_REQUEST_INCOMPLETE",
     "State the GPU class, GPU hours and cost cap being requested."),
    ("CHECKPOINT_PLAN_INCOMPLETE",
     "State save steps and max steps, with at least one checkpoint before the end."),
    ("EVALUATION_PLAN_INCOMPLETE",
     "State the scorer and its digest, the template digest, decoding settings, metrics and "
     "the held-out commitment."),
    ("ADAPTER_REQUIREMENTS_INCOMPLETE",
     "State the adapter method, rank, alpha and target modules."),
    ("ADAPTER_BASE_MISMATCH",
     "Stop. The adapter names a different base revision from the pinned base."),
    ("OUTPUT_VARIANTS_MISSING", "Declare each output variant the run is expected to produce."),
)
REASONS = tuple(code for code, _ in NEXT_ACTIONS)
READY_ACTION = ("OPERATOR_ALLOCATION_REVIEW",
                "Re-verify the dataset binding in estate-cards, then request operator review "
                "of the resource request. Nothing runs until an operator allocates resources "
                "for this exact preflight digest.")

_LAUNCH_CONTRACT = None


class PreflightError(ValueError):
    """The request is not a preflight request at all. No record is produced."""


def _launch_contract():
    """Load the sibling launch contract by path (``training`` is not a package)."""
    global _LAUNCH_CONTRACT
    if _LAUNCH_CONTRACT is None:
        path = Path(__file__).with_name("launch_contract.py")
        spec = importlib.util.spec_from_file_location("szl_forge_launch_contract", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LAUNCH_CONTRACT = module
    return _LAUNCH_CONTRACT


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False)
                          .encode("ascii")).hexdigest()


def canonical_bytes(record):
    return (json.dumps(record, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def binding_digest(binding):
    """Digest of a recipe binding, computed the way estate-cards computes it."""
    return _digest({k: v for k, v in binding.items() if k != "binding_sha256"})


def _pin(value):
    if (isinstance(value, dict) and isinstance(value.get("repo_id"), str)
            and REPO_ID.fullmatch(value["repo_id"]) and isinstance(value.get("revision"), str)
            and SHA40.fullmatch(value["revision"])):
        return {"repo_id": value["repo_id"], "revision": value["revision"]}
    return None


def _sha(value):
    return value if isinstance(value, str) and SHA256.fullmatch(value) else None


def _positive(value, integer=False):
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        return False
    return 0 < value < 2**53  # also refuses NaN, infinity and integers no float can hold


def _binding(binding, found):
    """Validate the binding as data and return its training and held-out references."""
    if binding is None:
        found.add("DATASET_BINDING_MISSING")
        return None
    refs = {"dataset", "revision", "split", "role", "row_count", "commitment_sha256", "row_sha256"}
    keys = {"schema", "recipe_id", "training", "heldout", "overlap_evidence",
            "launch_authorized", "binding_sha256"}
    ok = (isinstance(binding, dict) and set(binding) == keys
          and binding["schema"] == BINDING_SCHEMA
          and isinstance(binding["overlap_evidence"], list)
          and binding.get("launch_authorized") is False
          and isinstance(binding.get("recipe_id"), str) and SLUG.fullmatch(binding["recipe_id"])
          and _sha(binding.get("binding_sha256"))
          and all(isinstance(binding.get(side), list) and binding[side]
                  for side in ("training", "heldout")))
    if ok:
        for ref in binding["training"] + binding["heldout"]:
            if (not isinstance(ref, dict) or set(ref) != refs
                    or not isinstance(ref["dataset"], str)
                    or not ref["dataset"].startswith("dataset:")
                    or not REPO_ID.fullmatch(ref["dataset"][len("dataset:"):])
                    or not isinstance(ref["revision"], str) or not SHA40.fullmatch(ref["revision"])
                    or not _sha(ref["commitment_sha256"]) or not _sha(ref["row_sha256"])):
                ok = False
                break
        ok = ok and all(ref["role"] in ("train", "validation") for ref in binding["training"]) \
            and all(ref["role"] in ("test", "heldout", "sealed") for ref in binding["heldout"]) \
            and not ({ref["commitment_sha256"] for ref in binding["training"]}
                     & {ref["commitment_sha256"] for ref in binding["heldout"]})
    if ok:
        try:
            ok = binding_digest(binding) == binding["binding_sha256"]
        except (TypeError, ValueError):
            ok = False
    if not ok:
        found.add("DATASET_BINDING_INVALID")
        return None
    denied = _launch_contract().DENIED_DATASETS
    if any(ref["dataset"][len("dataset:"):].casefold() in denied
           for ref in binding["training"] + binding["heldout"]):
        found.add("DATASET_DENIED")
    project = lambda ref: {"dataset": ref["dataset"], "revision": ref["revision"],  # noqa: E731
                           "split": ref["split"], "role": ref["role"],
                           "commitment_sha256": ref["commitment_sha256"],
                           "row_sha256": ref["row_sha256"]}
    return {"recipe_id": binding["recipe_id"], "binding_sha256": binding["binding_sha256"],
            # The digest shows the binding is intact. Rights, admissions and overlap are
            # re-established only by estate-cards ``recipe_binding.verify``.
            "verification": "DIGEST_ONLY",
            "training": [project(ref) for ref in binding["training"]],
            "heldout": [project(ref) for ref in binding["heldout"]]}


def build(request):
    """Return the preflight record for ``request``: HOLD with reasons, or review-ready."""
    keys = {"lane", "candidate_id", "queue_row", "base", "tokenizer", "code", "dataset_binding",
            "config_sha256", "seed", "resource_request", "checkpoint_plan", "evaluation_plan",
            "adapter", "output_variants"}
    if not isinstance(request, dict) or set(request) != keys:
        raise PreflightError("preflight request has unexpected or missing keys")
    for field in ("lane", "candidate_id"):
        if not isinstance(request[field], str) or not SLUG.fullmatch(request[field]):
            raise PreflightError("invalid " + field)
    found = set()

    row = request["queue_row"]
    row_ok = (isinstance(row, dict) and row.get("training_schedulable") is True
              and row.get("role") in QUEUE_ROLES_SCHEDULABLE
              and isinstance(row.get("repo_id"), str) and isinstance(row.get("revision"), str)
              and SHA40.fullmatch(row["revision"]))
    if not row_ok:
        found.add("QUEUE_ROW_NOT_SCHEDULABLE")
    role = row.get("role") if isinstance(row, dict) else None

    base_in = request["base"] if isinstance(request["base"], dict) else {}
    base = _pin(base_in)
    if base is None:
        found.add("BASE_REVISION_NOT_PINNED")
    approval = _sha(base_in.get("approval_evidence_sha256"))
    if base_in.get("approved") is not True or approval is None:
        found.add("BASE_NOT_APPROVED")
    tokenizer = _pin(request["tokenizer"])
    if tokenizer is None:
        found.add("TOKENIZER_REVISION_NOT_PINNED")
    code_in = request["code"] if isinstance(request["code"], dict) else {}
    code = None
    if (isinstance(code_in.get("repo"), str) and REPO_ID.fullmatch(code_in["repo"])
            and isinstance(code_in.get("commit"), str) and SHA40.fullmatch(code_in["commit"])):
        code = {"repo": code_in["repo"], "commit": code_in["commit"]}
    else:
        found.add("CODE_COMMIT_NOT_PINNED")

    binding = _binding(request["dataset_binding"], found)

    config = _sha(request["config_sha256"])
    if config is None:
        found.add("CONFIG_DIGEST_MISSING")
    seed = request["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        found.add("SEED_MISSING")
        seed = None

    res_in = request["resource_request"] if isinstance(request["resource_request"], dict) else {}
    resource = None
    if (isinstance(res_in.get("gpu_class"), str) and res_in["gpu_class"]
            and _positive(res_in.get("gpu_hours")) and _positive(res_in.get("cost_cap_usd"))
            and set(res_in) == {"gpu_class", "gpu_hours", "cost_cap_usd"}):
        resource = {"gpu_class": res_in["gpu_class"], "gpu_hours": res_in["gpu_hours"],
                    "cost_cap_usd": res_in["cost_cap_usd"], "allocation": "NOT_ALLOCATED"}
    else:
        found.add("RESOURCE_REQUEST_INCOMPLETE")

    ckpt_in = request["checkpoint_plan"] if isinstance(request["checkpoint_plan"], dict) else {}
    checkpoint = None
    if (_positive(ckpt_in.get("save_steps"), integer=True)
            and _positive(ckpt_in.get("max_steps"), integer=True)
            and ckpt_in["save_steps"] < ckpt_in["max_steps"]
            and set(ckpt_in) == {"save_steps", "max_steps"}):
        checkpoint = {"save_steps": ckpt_in["save_steps"], "max_steps": ckpt_in["max_steps"],
                      "resume": "VERIFIED_MANIFEST_ONLY", "parent_digest_required": True}
    else:
        found.add("CHECKPOINT_PLAN_INCOMPLETE")

    eval_in = request["evaluation_plan"] if isinstance(request["evaluation_plan"], dict) else {}
    evaluation = None
    decoding = eval_in.get("decoding")
    metrics = eval_in.get("metrics")
    if (isinstance(eval_in.get("scorer_id"), str) and eval_in["scorer_id"]
            and _sha(eval_in.get("scorer_sha256")) and _sha(eval_in.get("template_sha256"))
            and _sha(eval_in.get("heldout_commitment_sha256"))
            and isinstance(decoding, dict) and decoding
            and all(isinstance(k, str) and (isinstance(v, (str, int, float)) or v is None)
                    and not (isinstance(v, float) and not math.isfinite(v))
                    for k, v in decoding.items())
            and isinstance(metrics, list) and metrics
            and all(isinstance(m, str) and m for m in metrics) and len(metrics) == len(set(metrics))
            and set(eval_in) == {"scorer_id", "scorer_sha256", "template_sha256", "decoding",
                                 "metrics", "heldout_commitment_sha256"}):
        evaluation = {"scorer_id": eval_in["scorer_id"], "scorer_sha256": eval_in["scorer_sha256"],
                      "template_sha256": eval_in["template_sha256"], "decoding": dict(decoding),
                      "metrics": sorted(metrics),
                      "heldout_commitment_sha256": eval_in["heldout_commitment_sha256"],
                      "independent_evaluator_required": True, "state": "NOT_RUN"}
        if binding is not None and evaluation["heldout_commitment_sha256"] not in {
                ref["commitment_sha256"] for ref in binding["heldout"]}:
            found.add("HELDOUT_COMMITMENT_MISMATCH")
    else:
        found.add("EVALUATION_PLAN_INCOMPLETE")

    adapter_in = request["adapter"]
    adapter = None
    if adapter_in is not None or role == "ADAPTER":
        adapter_in = adapter_in if isinstance(adapter_in, dict) else {}
        modules = adapter_in.get("target_modules")
        if (adapter_in.get("method") in _launch_contract().TRAINABLE_METHODS
                and _positive(adapter_in.get("rank"), integer=True)
                and _positive(adapter_in.get("alpha"))
                and isinstance(modules, list) and modules
                and all(isinstance(m, str) and m for m in modules)
                and len(modules) == len(set(modules))
                and set(adapter_in) == {"method", "rank", "alpha", "target_modules", "base"}):
            adapter = {"method": adapter_in["method"], "rank": adapter_in["rank"],
                       "alpha": adapter_in["alpha"], "target_modules": sorted(modules),
                       "base": _pin(adapter_in["base"])}
            if adapter["base"] is None:
                found.add("ADAPTER_REQUIREMENTS_INCOMPLETE")
            elif base is not None and adapter["base"] != base:
                found.add("ADAPTER_BASE_MISMATCH")
            if row_ok and role == "ADAPTER" and row.get("base_model") != adapter["base"]:
                found.add("ADAPTER_BASE_MISMATCH")
        else:
            found.add("ADAPTER_REQUIREMENTS_INCOMPLETE")

    variants_in = request["output_variants"]
    variants = []
    if (isinstance(variants_in, list) and variants_in
            and all(isinstance(v, dict) and set(v) == {"name", "format"}
                    and isinstance(v["name"], str) and SLUG.fullmatch(v["name"])
                    and isinstance(v["format"], str) and v["format"] for v in variants_in)
            and len({v["name"] for v in variants_in}) == len(variants_in)):
        # Every variant carries its own states: one built variant says nothing about another.
        variants = [{"name": v["name"], "format": v["format"], "artifact": "NOT_BUILT",
                     "evaluation": "NOT_RUN", "serving": "NOT_RUN", "deployment": "NOT_RUN"}
                    for v in sorted(variants_in, key=lambda v: v["name"])]
    else:
        found.add("OUTPUT_VARIANTS_MISSING")

    reasons = [code for code in REASONS if code in found]
    if len(reasons) != len(found):
        raise PreflightError("unranked hold reason")
    action_code, action_text = next(((c, t) for c, t in NEXT_ACTIONS if c in found), READY_ACTION)
    record = {
        "schema": SCHEMA,
        "lane": request["lane"],
        "candidate_id": request["candidate_id"],
        "state": "HOLD" if reasons else "ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW",
        "reasons": reasons,
        "next_action": {"code": action_code, "text": action_text},
        "subject": {"repo_id": row["repo_id"], "revision": row["revision"], "role": role}
                   if row_ok else None,
        "base": dict(base, approval_evidence_sha256=approval) if base else None,
        "tokenizer": tokenizer,
        "code": code,
        "dataset_binding": binding,
        "config_sha256": config,
        "seed": seed,
        "resource_request": resource,
        "checkpoint_plan": checkpoint,
        "evaluation_plan": evaluation,
        "adapter": adapter,
        "output_variants": variants,
        "launch_authorized": False,
        "training_started": False,
    }
    record["preflight_sha256"] = _digest(record)
    return record


def verify(record):
    """True only when the record's digest matches its own content and it authorizes nothing."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return False
    body = {k: v for k, v in record.items() if k != "preflight_sha256"}
    try:
        return (record.get("preflight_sha256") == _digest(body)
                and record.get("launch_authorized") is False
                and record.get("training_started") is False)
    except (TypeError, ValueError):
        return False
