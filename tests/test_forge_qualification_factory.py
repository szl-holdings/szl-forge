# SPDX-License-Identifier: Apache-2.0
"""Readiness queue, preflight, lineage ledger, release gates, lineage graph and dashboard.

CPU only and synthetic: no model, dataset, GPU, network or training run is involved.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "training")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_dashboard  # noqa: E402
import lineage_graph as lg  # noqa: E402
import preflight_record as pf  # noqa: E402
import readiness_queue as rq  # noqa: E402
import release_gates as rg  # noqa: E402
from lineage import chained_ledger as cl  # noqa: E402

A40, B40, C40 = "a" * 40, "b" * 40, "c" * 40
S = {name: hashlib.sha256(name.encode()).hexdigest() for name in (
    "train", "held", "row", "row2", "config", "approval", "scorer", "template", "evaluator", "ckpt1",
    "ckpt2", "artifact", "incumbent", "plan", "ev")}
DASH = ROOT / "training" / "dashboard"
PUBLIC = ["acme/base", "acme/model", "acme/data", "acme/code"]


def model(repo="acme/model", files=("model.safetensors", "config.json"), **over):
    row = {"repo_id": repo, "revision": A40, "visibility": "public", "declared_classification": None,
           "base_model": None,
           "files": None if files is None else [{"path": f, "bytes": 10} for f in files]}
    row.update(over)
    return row


def queue(*models):
    return rq.build({"schema": rq.SNAPSHOT_SCHEMA, "observed_at": "2026-12-29T10:00:00Z",
                     "source": "synthetic fixture", "models": list(models)})


def binding(**over):
    ref = {"dataset": "dataset:acme/data", "revision": C40, "row_count": 40}
    body = {"schema": pf.BINDING_SCHEMA, "recipe_id": "recipe-a",
            "training": [dict(ref, split="train", role="train", commitment_sha256=S["train"], row_sha256=S["row"])],
            "heldout": [dict(ref, split="test", role="test", commitment_sha256=S["held"], row_sha256=S["row2"])],
            "overlap_evidence": [], "launch_authorized": False}
    body.update(over)
    body["binding_sha256"] = pf.binding_digest(body)
    return body


def request(**over):
    base = {"repo_id": "acme/base", "revision": B40}
    body = {"lane": "lane-a", "candidate_id": "cand-1", "queue_row": queue(model())["rows"][0],
            "base": dict(base, approved=True, approval_evidence_sha256=S["approval"]),
            "tokenizer": dict(base), "code": {"repo": "acme/code", "commit": C40},
            "dataset_binding": binding(), "config_sha256": S["config"], "seed": 7,
            "resource_request": {"gpu_class": "l4", "gpu_hours": 2, "cost_cap_usd": 5},
            "checkpoint_plan": {"save_steps": 10, "max_steps": 100},
            "evaluation_plan": {"scorer_id": "exact", "scorer_sha256": S["scorer"], "template_sha256": S["template"],
                                "decoding": {"temperature": 0}, "metrics": ["accuracy"],
                                "heldout_commitment_sha256": S["held"]},
            "adapter": None, "output_variants": [{"name": "merged", "format": "safetensors"}]}
    body.update(over)
    return body


def observation(**over):
    ok = {"evidence_sha256": S["ev"], "artifact_sha256": S["artifact"]}
    body = {"lane": "lane-a", "candidate_id": "cand-1", "frozen_heldout_commitment_sha256": S["held"],
            "source_candidate": {"commit": A40, "open_candidates_in_lane": ["cand-1"]},
            "exact_ci": {"head_sha": A40, "all_required_passed": True, "branch_up_to_date": True,
                         "evidence_sha256": S["ev"]},
            "independent_review": {"reviewer": "r", "author": "a", "decision": "APPROVED",
                                   "reviewed_sha": A40, "evidence_sha256": S["ev"]},
            "protected_admission": {"decision": "ALLOW", "self_authorized": False, "candidate_id": "cand-1",
                                    "commit": A40, "evidence_sha256": S["ev"]},
            "artifact_existence": {"artifact_sha256": S["artifact"], "retained": True, "digest_verified_by_read": True},
            "independent_evaluation": dict(ok, independently_measured=True, meets_declared_thresholds=True,
                                           heldout_commitment_sha256=S["held"]),
            "runtime_compatibility": dict(ok, loaded_and_ran=True),
            "rollback_plan": {"incumbent_artifact_sha256": S["incumbent"], "plan_sha256": S["plan"]}}
    body.update(over)
    return body


STATE_BYTES = json.dumps({"global_step": 20, "log_history": [
    {"step": 10, "loss": 2.5}, {"step": 20, "loss": 1.5}, {"step": 20, "eval_loss": 9}]}).encode()
STATE_SHA = hashlib.sha256(STATE_BYTES).hexdigest()


def at(minute):
    return "2026-12-29T11:%02d:00Z" % minute


def run_record(minute, status, preflight, failure=None, run_id="run-1"):
    return {"at": at(minute), "run_id": run_id, "preflight_sha256": preflight["preflight_sha256"],
            "status": status, "scheduler_job_id": "job-9", "failure": failure}


def checkpoint(minute, step, name, parent=None, state=None):
    return {"at": at(minute), "run_id": "run-1", "step": step, "manifest_sha256": S[name],
            "parent_checkpoint_sha256": S[parent] if parent else None, "trainer_state_sha256": state}


def evaluation(minute, **over):
    body = {"at": at(minute), "run_id": "run-1", "checkpoint_manifest_sha256": S["ckpt2"], "evaluator_id": "ev-1",
            "evaluator_sha256": S["evaluator"], "scorer_id": "exact", "scorer_sha256": S["scorer"],
            "heldout_commitment_sha256": S["held"], "independent": True, "status": "MEASURED",
            "results": [{"metric": "accuracy", "value": 0.5, "n": 12, "ci_low": 0.2, "ci_high": 0.8}]}
    body.update(over)
    return body


@pytest.fixture
def full(tmp_path):
    """A ledger with a failure, a resume, two checkpoints, an evaluation and a release decision."""
    ledger, pre = cl.ChainedLedger(tmp_path / "ledger.jsonl"), pf.build(request())
    gates = rg.decide(observation())
    decision = {"lane": "lane-a", "candidate_id": "cand-1", "gates": gates}
    for kind, record in [
        ("preflight", {"at": at(0), "preflight": pre}),
        ("run", run_record(1, "STARTED", pre)),
        ("checkpoint", checkpoint(2, 10, "ckpt1")),
        ("run", run_record(3, "FAILED", pre, "OUT_OF_MEMORY")),
        ("run", run_record(4, "RESUMED", pre)),
        ("checkpoint", checkpoint(5, 20, "ckpt2", "ckpt1", STATE_SHA)),
        ("run", run_record(6, "COMPLETED", pre)),
        ("evaluation", evaluation(7)),
        ("release_decision", dict(decision, at=at(8), decision=gates["release"], decided_by=None)),
        ("review", {"at": at(9), "subject_sha256": gates["gates_sha256"], "reviewer": "secret-reviewer",
                    "author": "someone", "decision": "APPROVED"}),
        ("signal", {"at": at(10), "kind": "GPU_IDLE", "value": "1 idle", "source": "scheduler"}),
    ]:
        ledger.append(kind, record)
    return ledger, pre, gates


# --- readiness queue -------------------------------------------------------------------
@pytest.mark.parametrize("files, declared, role, schedulable", [
    (("model.safetensors", "config.json"), None, "TRAINED_ARTIFACT_CANDIDATE", True),
    (("model.safetensors",), None, "UNRESOLVED_ROLE", False),
    (("adapter_model.safetensors", "adapter_config.json"), None, "ADAPTER", False),
    (("model.gguf",), None, "QUANTIZED_DERIVATIVE", False),
    (("arrays.npz",), None, "NUMERIC_ARCHIVE", False),
    (("model.safetensors", "config.json", "model.gguf"), None, "MIXED_ARTIFACT", False),
    (("README.md",), None, "NON_MODEL_ARTIFACT", False),
    (("training_args.bin", "config.json"), None, "NON_MODEL_ARTIFACT", False),
    (("model.safetensors", "config.json"), "SOFTWARE_OR_SPEC_MIRROR", "NON_MODEL_ARTIFACT", False),
    (None, None, "UNRESOLVED_ROLE", False),
])
def test_queue_classifies_and_never_schedules_non_models(files, declared, role, schedulable):
    row = queue(model(files=files, declared_classification=declared))["rows"][0]
    assert (row["role"], row["training_schedulable"]) == (role, schedulable)
    assert row["training_authorized"] is False and row["next_action"]["text"]


def test_queue_without_an_inventory_is_unavailable_and_private_rows_are_not_named():
    assert rq.build(None)["status"] == "UNAVAILABLE" and rq.build(None)["rows"] == []
    built = queue(model(), model("acme/hidden-one", visibility="private"))
    public = rq.project_public(built)
    assert b"hidden-one" not in rq.canonical_bytes(public)
    assert public["withheld"]["private_rows"] == 1
    adapter = model("acme/adapter", files=("adapter_model.safetensors", "adapter_config.json"),
                    base_model={"repo_id": "acme/hidden-one", "revision": B40})
    named = rq.project_public(queue(adapter, model("acme/hidden-one", visibility="private")))
    assert b"hidden-one" not in rq.canonical_bytes(named) and named["rows"][0]["base_model"] == "WITHHELD"
    with pytest.raises(rq.QueueError):
        queue(model(), model("ACME/model"))
    with pytest.raises(rq.QueueError):
        queue(model(revision="main"))


# --- preflight -------------------------------------------------------------------------
def test_complete_preflight_is_review_ready_and_launches_nothing():
    record = pf.build(request())
    assert record["state"] == "ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW" and record["reasons"] == []
    assert record["launch_authorized"] is False and record["training_started"] is False
    assert record["resource_request"]["allocation"] == "NOT_ALLOCATED"
    assert record["dataset_binding"]["verification"] == "DIGEST_ONLY"
    assert pf.canonical_bytes(record) == pf.canonical_bytes(pf.build(request())) and pf.verify(record)
    assert not pf.verify(dict(record, seed=8))


@pytest.mark.parametrize("over, reason", [
    ({"queue_row": queue(model(files=("model.gguf",)))["rows"][0]}, "QUEUE_ROW_NOT_SCHEDULABLE"),
    ({"base": {"repo_id": "acme/base", "revision": "main"}}, "BASE_REVISION_NOT_PINNED"),
    ({"base": {"repo_id": "acme/base", "revision": B40}}, "BASE_NOT_APPROVED"),
    ({"tokenizer": {"repo_id": "acme/base"}}, "TOKENIZER_REVISION_NOT_PINNED"),
    ({"code": None}, "CODE_COMMIT_NOT_PINNED"),
    ({"dataset_binding": None}, "DATASET_BINDING_MISSING"),
    ({"dataset_binding": dict(binding(), recipe_id="edited")}, "DATASET_BINDING_INVALID"),
    ({"dataset_binding": dict(binding(), note="x")}, "DATASET_BINDING_INVALID"),
    ({"dataset_binding": binding(heldout=binding()["training"])}, "DATASET_BINDING_INVALID"),
    ({"config_sha256": None}, "CONFIG_DIGEST_MISSING"),
    ({"seed": True}, "SEED_MISSING"),
    ({"resource_request": {"gpu_class": "l4"}}, "RESOURCE_REQUEST_INCOMPLETE"),
    ({"checkpoint_plan": {"save_steps": 100, "max_steps": 100}}, "CHECKPOINT_PLAN_INCOMPLETE"),
    ({"evaluation_plan": None}, "EVALUATION_PLAN_INCOMPLETE"),
    ({"evaluation_plan": dict(request()["evaluation_plan"], heldout_commitment_sha256=S["row"])},
     "HELDOUT_COMMITMENT_MISMATCH"),
    ({"adapter": {"method": "qlora"}}, "ADAPTER_REQUIREMENTS_INCOMPLETE"),
    ({"adapter": {"method": "qlora", "rank": 8, "alpha": 16, "target_modules": ["q"], "base": None}},
     "ADAPTER_REQUIREMENTS_INCOMPLETE"),
    ({"resource_request": {"gpu_class": "l4", "gpu_hours": 10**400, "cost_cap_usd": 5}},
     "RESOURCE_REQUEST_INCOMPLETE"),
    ({"output_variants": []}, "OUTPUT_VARIANTS_MISSING"),
])
def test_each_missing_or_wrong_input_holds(over, reason):
    record = pf.build(request(**over))
    assert record["state"] == "HOLD" and reason in record["reasons"]


def test_sealed_split_cannot_be_training_data_and_denied_datasets_hold():
    sealed = [dict(binding()["training"][0], role="sealed")]
    assert "DATASET_BINDING_INVALID" in pf.build(request(dataset_binding=binding(training=sealed)))["reasons"]
    same = [dict(binding()["training"][0], commitment_sha256=S["held"])]
    assert "DATASET_BINDING_INVALID" in pf.build(request(dataset_binding=binding(training=same)))["reasons"]
    denied = "dataset:" + sorted(pf._launch_contract().DENIED_DATASETS)[0]
    bad = [dict(binding()["training"][0], dataset=denied)]
    assert "DATASET_DENIED" in pf.build(request(dataset_binding=binding(training=bad)))["reasons"]


def test_adapter_must_name_the_base_its_queue_row_records():
    base = {"repo_id": "acme/base", "revision": B40}
    files = ("adapter_model.safetensors", "adapter_config.json")
    adapter = {"method": "qlora", "rank": 8, "alpha": 16, "target_modules": ["q", "v"], "base": base}
    good = queue(model(files=files, base_model=base))["rows"][0]
    assert pf.build(request(queue_row=good, adapter=adapter))["reasons"] == []
    other = queue(model(files=files, base_model={"repo_id": "acme/other", "revision": B40}))["rows"][0]
    assert pf.build(request(queue_row=other, adapter=adapter))["reasons"] == ["ADAPTER_BASE_MISMATCH"]


# --- ledger ----------------------------------------------------------------------------
def test_ledger_detects_edits_reordering_and_truncation(full):
    ledger = full[0]
    assert ledger.verify() == (True, 11, -1, "VERIFIED")
    raw = ledger.path.read_bytes()
    lines = raw.splitlines(keepends=True)
    edited = raw.replace(b"OUT_OF_MEMORY", b"NODE_FAILURE_")
    for damaged, index in ((edited, 3), (b"".join(lines[:4] + lines[5:]), 4),
                           (b"".join([lines[1], lines[0]] + lines[2:]), 0), (raw[:-5], 10)):
        ledger.path.write_bytes(damaged)
        ok, _, where, _ = ledger.verify()
        assert not ok and where == index
        with pytest.raises(cl.LedgerError):
            ledger.append("signal", {"at": at(11), "kind": "GPU_IDLE", "value": "x", "source": "y"})


def test_ledger_refuses_forged_or_out_of_order_records(tmp_path):
    ledger, pre = cl.ChainedLedger(tmp_path / "l.jsonl"), pf.build(request())
    held = pf.build(request(seed=None))

    def refuse(kind, record):
        with pytest.raises(cl.LedgerError):
            ledger.append(kind, record)

    refuse("preflight", {"at": at(0), "preflight": dict(pre, seed=8)})
    forged = {k: v for k, v in held.items() if k != "preflight_sha256"}
    forged["state"] = "ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW"
    refuse("preflight", {"at": at(0), "preflight": dict(forged, preflight_sha256=cl.canonical_hash(forged))})
    ledger.append("preflight", {"at": at(0), "preflight": held})
    refuse("run", run_record(1, "STARTED", held))
    ledger.append("preflight", {"at": at(1), "preflight": pre})
    refuse("run", run_record(2, "COMPLETED", pre))
    refuse("run", run_record(0, "STARTED", pre))
    ledger.append("run", run_record(2, "STARTED", pre))
    refuse("run", run_record(3, "FAILED", pre, "ran out of memory on /home/private"))
    refuse("run", run_record(3, "STARTED", pre))
    refuse("run", run_record(3, "STARTED", pre, run_id="withheld-run-1"))
    refuse("run", run_record(3, "STARTED", pre, run_id="Run on /home/private"))
    refuse("checkpoint", checkpoint(3, 10, "ckpt2", "ckpt1"))
    refuse("checkpoint", checkpoint(3, 101, "ckpt1"))
    ledger.append("run", run_record(3, "FAILED", pre, "PREEMPTED"))
    refuse("run", run_record(4, "RESUMED", pre))
    refuse("checkpoint", checkpoint(4, 10, "ckpt1"))
    refuse("signal", {"at": at(4), "kind": "GPU_IDLE", "value": "0", "source": "simulated"})


def test_evaluation_must_match_the_frozen_plan(full):
    ledger = full[0]
    entries = ledger.read()[0]
    cl.validate_record("evaluation", evaluation(12), entries)
    row = evaluation(12)["results"][0]
    for over in ({"heldout_commitment_sha256": S["train"]}, {"scorer_sha256": S["ev"]},
                 {"checkpoint_manifest_sha256": S["artifact"]}, {"results": []},
                 {"results": [dict(row, metric="other")]}, {"results": [row, row]},
                 {"results": [dict(row, ci_low=0.6)]}):
        with pytest.raises(cl.LedgerError):
            cl.validate_record("evaluation", evaluation(12, **over), entries)


def test_owner_qualification_needs_the_same_eligible_gates(full, tmp_path):
    entries, gates = full[0].read()[0], full[2]
    record = {"at": at(12), "lane": "lane-a", "candidate_id": "cand-1", "gates": gates,
              "decision": "QUALIFIED_BY_OWNER", "decided_by": "owner"}
    cl.validate_record("release_decision", record, entries)
    held = rg.decide(observation(exact_ci=None))
    lying = {k: v for k, v in held.items() if k != "gates_sha256"}
    lying["release"] = "ELIGIBLE_FOR_OWNER_RELEASE_REVIEW"
    lying["gates_sha256"] = cl.canonical_hash(lying)
    for over, history in (({"decided_by": None}, entries), ({}, []), ({"gates": held}, entries),
                          ({"gates": lying, "decision": lying["release"], "decided_by": None}, entries),
                          ({"candidate_id": "cand-2"}, entries)):
        with pytest.raises(cl.LedgerError):
            cl.validate_record("release_decision", dict(record, **over), history)
    assert cl.RELEASE_GATES == rg.RELEASE_DIMENSIONS


# --- release gates ---------------------------------------------------------------------
def test_all_gates_pass_gives_only_owner_review():
    record = rg.decide(observation())
    assert record["release"] == "ELIGIBLE_FOR_OWNER_RELEASE_REVIEW"
    assert record["release_authorized"] is False
    assert (record["serving_state"], record["deployment_state"]) == ("NOT_RUN", "NOT_RUN")


@pytest.mark.parametrize("name, value, reason", [
    ("source_candidate", {"commit": A40, "open_candidates_in_lane": ["cand-1", "cand-2"]},
     "NOT_EXACTLY_ONE_CANDIDATE_IN_LANE"),
    ("exact_ci", dict(observation()["exact_ci"], head_sha=B40), "CI_RAN_ON_A_DIFFERENT_HEAD"),
    ("exact_ci", dict(observation()["exact_ci"], branch_up_to_date=False), "BRANCH_NOT_UP_TO_DATE"),
    ("independent_review", dict(observation()["independent_review"], reviewer="A"), "REVIEWER_IS_AUTHOR"),
    ("protected_admission", dict(observation()["protected_admission"], self_authorized=True),
     "ADMISSION_SELF_AUTHORIZED_OR_UNSTATED"),
    ("artifact_existence", dict(observation()["artifact_existence"], retained=False), "EPHEMERAL_OUTPUT_NOT_RETAINED"),
    ("independent_evaluation", dict(observation()["independent_evaluation"], artifact_sha256=S["row"]),
     "MEASURED_ON_A_DIFFERENT_ARTIFACT"),
    ("independent_evaluation", dict(observation()["independent_evaluation"], heldout_commitment_sha256=S["train"]),
     "NOT_THE_FROZEN_HELDOUT_COMMITMENT"),
    ("runtime_compatibility", None, "RUNTIME_COMPATIBILITY_NOT_RUN"),
    ("rollback_plan", {"incumbent_artifact_sha256": S["artifact"], "plan_sha256": S["plan"]}, "INCUMBENT_IS_THE_CANDIDATE"),
])
def test_each_gate_holds_alone(name, value, reason):
    record = rg.decide(observation(**{name: value}))
    assert record["release"] == "HOLD" and reason in record["dimensions"][name]["reasons"]


def test_green_ci_alone_releases_nothing():
    only_ci = {k: v for k, v in observation().items()
               if k in ("lane", "candidate_id", "source_candidate", "exact_ci")}
    record = rg.decide(only_ci)
    assert record["dimensions"]["exact_ci"]["status"] == "PASS" and record["release"] == "HOLD"
    assert rg.decide(None)["release"] == "HOLD"


# --- graph, evidence, dashboard ----------------------------------------------------------
def test_graph_shows_failures_separate_signals_and_no_reviewer(full):
    built = lg.build(full[0].read()[0], observed_at=at(30), public_ids=PUBLIC)
    nodes = {n["id"]: n for n in built["nodes"]}
    run = nodes["run:run-1"]
    assert run["state"] == "COMPLETED" and run["detail"]["last_failure"] == "OUT_OF_MEMORY"
    assert nodes["progress:run-1"]["detail"]["last_step"] == 20
    assert not any("signal:gpu_idle" in (e["source"], e["target"]) for e in built["edges"])
    assert {n["state"] for n in nodes.values() if n["kind"] == "dataset_revision"} == {"BOUND"}
    assert {n["state"] for n in nodes.values() if n["kind"] == "review"} == {"APPROVED"}
    assert b"secret-reviewer" not in lg.canonical_bytes(built)
    kinds = {e["kind"] for e in built["edges"]}
    assert {"TRAINS", "HELD_OUT_FROM", "BASE_OF", "LAUNCHED_AS", "RESUMED_INTO", "EVALUATED_AS",
            "CONSIDERED_FOR", "REVIEWED_AS"} <= kinds


def test_a_private_code_repository_also_withholds_the_candidate(full):
    built = lg.build(full[0].read()[0], observed_at=at(30), public_ids=PUBLIC[:3])
    assert built["withheld"]["withheld_candidates"] == 1
    assert b"cand-1" not in lg.canonical_bytes(built)


def test_a_candidate_using_a_private_repository_is_not_named(full):
    entries = full[0].read()[0]
    built = lg.build(entries, observed_at=at(30), public_ids=["acme/base", "acme/model"])
    evidence = lg.build_evidence(entries, observed_at=at(30), public_ids=["acme/base", "acme/model"])
    for blob in (lg.canonical_bytes(built), lg.canonical_bytes(evidence)):
        for name in (b"acme/data", b"cand-1", b"lane-a", b"recipe-a", b"run-1\"", C40.encode()):
            assert name not in blob.replace(b"withheld-run-1", b"")
    assert built["withheld"]["withheld_candidates"] == 1


def test_a_run_without_checkpoints_has_no_progress(tmp_path):
    ledger, pre = cl.ChainedLedger(tmp_path / "l.jsonl"), pf.build(request())
    ledger.append("preflight", {"at": at(0), "preflight": pre})
    ledger.append("run", run_record(1, "STARTED", pre))
    entries = ledger.read()[0]
    nodes = {n["id"]: n for n in lg.build(entries, observed_at=at(9), public_ids=PUBLIC)["nodes"]}
    assert nodes["progress:run-1"]["state"] == "UNAVAILABLE"
    series = lg.build_evidence(entries, observed_at=at(9), public_ids=PUBLIC)["loss"][0]
    assert series["state"] == "NO_TRAINER_EVIDENCE" and series["points"] == []


def test_loss_is_copied_from_the_bound_trainer_state_only(full):
    entries = full[0].read()[0]
    evidence = lg.build_evidence(entries, observed_at=at(30), public_ids=PUBLIC, trainer_states={"run-1": STATE_BYTES})
    assert evidence["loss"][0]["points"] == [{"step": 10, "loss": 2.5}, {"step": 20, "loss": 1.5}]
    with pytest.raises(lg.GraphError):
        lg.build_evidence(entries, observed_at=at(30), trainer_states={"run-1": STATE_BYTES + b" "})
    with pytest.raises(lg.GraphError):
        lg.build_evidence(entries, observed_at=at(30), trainer_states={"run-2": STATE_BYTES})


def _node():
    node = shutil.which("node")
    if node is None and not os.environ.get("CI"):
        pytest.skip("Node.js is not installed")
    assert node, "Node.js is required in CI for the dashboard contract"
    return node


def test_dashboard_folder_and_page_contract(full, tmp_path):
    node, out = _node(), tmp_path / "out"
    build_dashboard.build(full[0].path, out, observed_at=at(30), public_ids=PUBLIC,
                          trainer_states={"run-1": STATE_BYTES})
    assert sorted(p.name for p in out.iterdir()) == sorted([*build_dashboard.PAGE, "graph.json", "evidence.json"])
    with pytest.raises(SystemExit):
        build_dashboard.build(full[0].path, out, observed_at=at(30))
    result = subprocess.run([node, "--test", "tests/training_dashboard.test.mjs"], cwd=ROOT, text=True,
                            encoding="utf-8", capture_output=True, timeout=120, check=False,
                            env=dict(os.environ, DASHBOARD_DIR=str(out)))
    assert result.returncode == 0, result.stdout + result.stderr


def test_broken_ledger_builds_no_dashboard(full, tmp_path):
    full[0].path.write_bytes(full[0].path.read_bytes().replace(b"OUT_OF_MEMORY", b"NODE_FAILURE_"))
    with pytest.raises(SystemExit):
        build_dashboard.build(full[0].path, tmp_path / "out", observed_at=at(30))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["-O", "-OO"])
def test_optimized_python_gives_the_same_bytes(full, tmp_path, flag):
    outputs = []
    for index, flags in enumerate(([], [flag])):
        out = tmp_path / str(index)
        result = subprocess.run([sys.executable, *flags, "training/build_dashboard.py", "--ledger", str(full[0].path),
                                 "--out", str(out), "--observed-at", at(30)], cwd=ROOT, text=True,
                                capture_output=True, timeout=120, check=False)
        assert result.returncode == 0, result.stderr
        outputs.append((out / "graph.json").read_bytes())
    assert outputs[0] == outputs[1]


def test_inputs_are_not_mutated():
    body, obs = request(), observation()
    before = copy.deepcopy((body, obs))
    pf.build(body)
    rg.decide(obs)
    assert (body, obs) == before
