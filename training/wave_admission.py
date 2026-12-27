#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared offline admission for DPO and eval waves (FORGE-01).

The SFT launcher already evaluates training/launch_contract.py before it imports
a model stack, reads HF_TOKEN, or writes. DPO and eval previously accepted bare
model and dataset ids. This module is the admission those entry points call
first. It reads local JSON only. It does not import torch, transformers,
datasets, or unsloth, and it does not read credentials.

A checksum does not authenticate an operator. Authorization must be an explicit
ALLOW with a scope matching the wave kind and an unexpired window. This module
does not verify a GPU Bridge lease signature; a missing or self-declared
authorization is rejected.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "szl.forge.wave-admission/v1"
IMMUTABLE = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
KINDS = ("dpo", "eval")
PREFERENCE_FIELDS = ("prompt", "chosen", "rejected")
# The only evaluation behaviour eval_wave.py implements. A manifest that names
# anything else would describe a measurement that was not made.
EVAL_CONTRACT = {"scorer": "verbatim", "template": "chat", "decoding": "greedy"}


def _launch_contract():
    """The SFT contract owns the refused-corpus list and the example floor."""
    path = Path(__file__).resolve().parent / "launch_contract.py"
    spec = importlib.util.spec_from_file_location("szl_launch_contract_shared", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unique(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def recipe_digest(kind: str, settings: dict) -> str:
    """Digest of the settings a wave will actually run with."""
    body = {"kind": kind, "settings": settings}
    data = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _plain(value: Any) -> str | None:
    """Text of a prompt or answer with whitespace collapsed; None if unusable."""
    if isinstance(value, str):
        text = " ".join(value.split())
        return f"text:{text}" if text else None
    if not isinstance(value, list) or not value:
        return None
    parts = []
    for message in value:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            return None
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        parts.append([message["role"], " ".join(content.split())])
    # Tagged, so text that looks like a serialized chat is not taken for one.
    return "chat:" + json.dumps(parts)


def preference_problem(rows: Any) -> str | None:
    """Return why preference rows cannot train a DPO wave, or None."""
    floor = _launch_contract().MIN_ACCEPTED_EXAMPLES
    seen = set()
    count = 0
    for index, row in enumerate(rows):
        key = tuple(_plain(row.get(f)) for f in PREFERENCE_FIELDS) if isinstance(row, dict) else (None,)
        if None in key:
            return f"PREFERENCE_ROW_INVALID: row {index} needs prompt, chosen and rejected"
        if key[1] == key[2]:
            return f"PREFERENCE_ROW_NOT_A_PREFERENCE: row {index} chosen equals rejected"
        if key in seen:
            return f"PREFERENCE_ROW_DUPLICATE: row {index}"
        seen.add(key)
        count += 1
    if count < floor:
        return f"PREFERENCE_FLOOR: {count} pairs; DPO requires {floor}"
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pin(value: Any, role: str, codes: list[str], errors: list[str], config_dir: Path) -> dict | None:
    if not isinstance(value, dict):
        codes.append("ADMISSION_PIN_MISSING")
        errors.append(f"{role} pin is missing")
        return None
    if "path" in value:
        raw = value.get("path")
        digest = value.get("sha256")
        if not isinstance(raw, str) or not raw:
            codes.append("ADMISSION_LOCAL_ARTIFACT_INVALID")
            errors.append(f"{role} local path is missing")
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = config_dir / path
        if path.is_symlink() or not path.is_file():
            codes.append("ADMISSION_LOCAL_ARTIFACT_INVALID")
            errors.append(f"{role} local artifact is missing or a symlink")
            return None
        if not isinstance(digest, str) or not SHA256.fullmatch(digest) or _sha256(path) != digest:
            codes.append("ADMISSION_HASH_MISMATCH")
            errors.append(f"{role} local artifact hash does not match")
            return None
        return {"kind": "local", "path": str(path), "sha256": digest}
    ident, revision = value.get("id"), value.get("revision")
    if not isinstance(ident, str) or not REPO_ID.fullmatch(ident):
        codes.append("ADMISSION_PIN_NOT_IMMUTABLE")
        errors.append(f"{role} id is not an org/name repository id")
        return None
    if not isinstance(revision, str) or not IMMUTABLE.fullmatch(revision):
        codes.append("ADMISSION_PIN_NOT_IMMUTABLE")
        errors.append(f"{role} revision is not an immutable 40-character commit SHA")
        return None
    return {"kind": "hub", "id": ident, "revision": revision}


def _model_pin(value: Any, role: str, codes: list[str], errors: list[str], config_dir: Path) -> dict | None:
    if isinstance(value, dict) and "path" in value:
        codes.append("ADMISSION_LOCAL_MODEL_UNSUPPORTED")
        errors.append(f"{role} must be a Hub id and revision; one file hash cannot pin a model directory")
        return None
    return _pin(value, role, codes, errors, config_dir)


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.endswith("Z"):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def evaluate(config: Any, *, config_dir: Path, expected_kind: str, now: datetime | None = None) -> dict:
    codes: list[str] = []
    errors: list[str] = []
    now = now or datetime.now(timezone.utc)
    decision: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "kind": None,
        "codes": codes,
        "errors": errors,
        "model": None,
        "dataset": None,
        "models": [],
    }
    if not isinstance(config, dict):
        codes.append("ADMISSION_CONFIG_INVALID")
        errors.append("config is not a JSON object")
        return decision
    if config.get("schema") != SCHEMA:
        codes.append("ADMISSION_CONFIG_INVALID")
        errors.append(f"config schema must be {SCHEMA}")
    kind = config.get("kind")
    if kind not in KINDS:
        codes.append("ADMISSION_KIND_INVALID")
        errors.append("kind must be dpo or eval")
    elif kind != expected_kind:
        codes.append("ADMISSION_KIND_MISMATCH")
        errors.append(f"this launcher requires kind {expected_kind}")
    else:
        decision["kind"] = kind

    auth = config.get("authorization")
    if not isinstance(auth, dict):
        codes.append("ADMISSION_AUTHORIZATION_MISSING")
        errors.append("authorization is missing")
    else:
        if auth.get("decision") != "ALLOW":
            codes.append("ADMISSION_NOT_AUTHORIZED")
            errors.append("authorization decision is not ALLOW")
        if auth.get("scope") != expected_kind:
            codes.append("ADMISSION_SCOPE_MISMATCH")
            errors.append("authorization scope does not match the wave kind")
        if auth.get("self_authorized", False) is not False:
            codes.append("ADMISSION_SELF_AUTHORIZED")
            errors.append("a wave cannot authorize itself")
        expires = _time(auth.get("expires_at"))
        if expires is None:
            codes.append("ADMISSION_AUTHORIZATION_EXPIRY_INVALID")
            errors.append("authorization expires_at must be UTC YYYY-MM-DDTHH:MM:SSZ")
        elif expires <= now:
            codes.append("ADMISSION_AUTHORIZATION_EXPIRED")
            errors.append("authorization has expired")
        if auth.get("revoked", False) is not False:
            codes.append("ADMISSION_AUTHORIZATION_REVOKED")
            errors.append("authorization is revoked, or revoked is not a JSON boolean")

    rights = config.get("rights")
    if expected_kind == "dpo":
        if rights != "ADMITTED_FOR_TRAINING":
            codes.append("ADMISSION_RIGHTS_NOT_ADMITTED")
            errors.append("DPO requires rights ADMITTED_FOR_TRAINING")
        decision["model"] = _model_pin(config.get("model"), "model", codes, errors, config_dir)
        decision["dataset"] = _pin(config.get("dataset"), "dataset", codes, errors, config_dir)
        if config.get("tokenizer") is not None:
            codes.append("ADMISSION_TOKENIZER_PIN_UNSUPPORTED")
            errors.append("the DPO wave loads the tokenizer from the model pin; a separate pin would be ignored")
        holdout = config.get("holdout_sha256")
        train = config.get("train_sha256")
        if not isinstance(holdout, str) or not SHA256.fullmatch(holdout):
            codes.append("ADMISSION_HOLDOUT_PIN_MISSING")
            errors.append("DPO requires an exact holdout sha256")
        if isinstance(train, str) and isinstance(holdout, str) and train == holdout:
            codes.append("ADMISSION_HOLDOUT_REUSED")
            errors.append("holdout sha256 must not equal the training split sha256")
        if config.get("preference_fields") != list(PREFERENCE_FIELDS):
            codes.append("ADMISSION_PREFERENCE_FIELDS_INVALID")
            errors.append("DPO preference fields must be prompt, chosen, rejected")
    elif expected_kind == "eval":
        if rights != "ADMITTED_FOR_EVALUATION":
            codes.append("ADMISSION_RIGHTS_NOT_ADMITTED")
            errors.append("eval requires rights ADMITTED_FOR_EVALUATION")
        models = config.get("models")
        if not isinstance(models, list) or not models:
            codes.append("ADMISSION_MODELS_MISSING")
            errors.append("eval requires a nonempty models list")
        else:
            seen = set()
            pinned = []
            for i, item in enumerate(models):
                pin = _model_pin(item, f"models[{i}]", codes, errors, config_dir)
                key = json.dumps(pin, sort_keys=True) if pin else None
                if key and key in seen:
                    codes.append("ADMISSION_DUPLICATE_MODEL")
                    errors.append("eval model pins must be distinct")
                if key:
                    seen.add(key)
                pinned.append(pin)
            decision["models"] = pinned
        for field, supported in EVAL_CONTRACT.items():
            value = config.get(field)
            if not isinstance(value, str) or not value.strip():
                codes.append("ADMISSION_EVAL_CONTRACT_MISSING")
                errors.append(f"eval requires {field}")
            elif value != supported:
                codes.append("ADMISSION_EVAL_CONTRACT_UNSUPPORTED")
                errors.append(f"eval {field} must be {supported}; this wave implements nothing else")

    recipe = config.get("recipe_sha256")
    if not isinstance(recipe, str) or not SHA256.fullmatch(recipe):
        codes.append("ADMISSION_RECIPE_PIN_MISSING")
        errors.append("recipe_sha256 must be a lowercase sha256")
    decision["recipe_sha256"] = recipe

    decision["codes"] = sorted(set(codes))
    decision["ok"] = not decision["codes"]
    return decision


def evaluate_path(path: str | Path, *, expected_kind: str) -> dict:
    config_path = Path(path)
    try:
        raw = config_path.read_bytes()
        config = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError) as exc:
        return {
            "schema": SCHEMA,
            "ok": False,
            "kind": None,
            "codes": ["ADMISSION_CONFIG_UNREADABLE"],
            "errors": [f"config is unreadable ({exc})"],
            "model": None,
            "dataset": None,
            "models": [],
        }
    decision = evaluate(config, config_dir=config_path.parent, expected_kind=expected_kind)
    decision["config_sha256"] = hashlib.sha256(raw).hexdigest()
    return decision
