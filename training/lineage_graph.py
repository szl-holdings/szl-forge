# SPDX-License-Identifier: Apache-2.0
"""Training lineage graph and evidence series, built only from ledger records.

    dataset revision -> recipe <- base
    recipe -> run -> checkpoint -> evaluation -> release

Output 1, ``build``: ``szl.evidence-graph/v1`` with ``domain: "training"`` (the
node and edge shape estate-cards emits for datasets).
Output 2, ``build_evidence``: ``szl.forge.training-evidence/v1`` with recorded
loss points and held-out results for charts and tables.

Rules. Progress exists only where a checkpoint record or bound trainer state
exists. Scheduler queue state, resident inference and an idle GPU are separate
signal nodes with no edge to any run. Loss points are copied from trainer state
bytes whose SHA-256 a checkpoint record names; nothing is smoothed, interpolated
or filled in. Failed and aborted runs stay in the graph. Repositories outside
``public_ids`` are counted and never named; a candidate that uses one has its
lane, recipe, candidate and run names withheld too. Reviewers are never named.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

GRAPH_SCHEMA = "szl.evidence-graph/v1"
EVIDENCE_SCHEMA = "szl.forge.training-evidence/v1"
SCOPE = "PUBLIC_AGGREGATES_ONLY"
DOMAIN = "training"
STAMP = re.compile(r"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ\Z")
MAX_NODES = 5_000
MAX_EDGES = 20_000
MAX_LOSS_POINTS = 20_000


class GraphError(ValueError):
    """The graph cannot be built from these records."""


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def _entries(entries):
    if not isinstance(entries, (list, tuple)):
        raise GraphError("ledger entries required")
    for entry in entries:
        if not isinstance(entry, dict) or not {"type", "record", "entry_hash"} <= set(entry):
            raise GraphError("not a ledger entry")
    return list(entries)


def _repos(pre):
    """Every repository a preflight names."""
    out = [pre[k]["repo_id"] for k in ("subject", "base", "tokenizer") if pre.get(k)]
    if pre.get("code"):
        out.append(pre["code"]["repo"])
    if pre.get("adapter") and pre["adapter"].get("base"):
        out.append(pre["adapter"]["base"]["repo_id"])
    if pre.get("dataset_binding"):
        for side in ("training", "heldout"):
            out += [ref["dataset"].split(":", 1)[1] for ref in pre["dataset_binding"][side]]
    return out


def _public_names(entries, public_ids):
    """Return ``(candidates, runs, withheld)``: the names each may carry in public output.

    A candidate is named only if every repository its preflights name is public. A
    candidate or run seen only in other records is not known to be public, so it is
    withheld as well.
    """
    public = {name.casefold() for name in public_ids}
    clean, of_preflight, candidates, runs = {}, {}, {}, {}
    for entry in entries:
        if entry["type"] == "preflight":
            pre = entry["record"]["preflight"]
            key = (pre["lane"], pre["candidate_id"])
            of_preflight[pre["preflight_sha256"]] = key
            clean[key] = clean.get(key, True) and all(r.casefold() in public for r in _repos(pre))
        elif entry["type"] == "release_decision":
            clean.setdefault((entry["record"]["lane"], entry["record"]["candidate_id"]), False)
    for key, ok in clean.items():
        candidates[key] = key if ok else ("withheld", "withheld-candidate-%d" % (len(candidates) + 1))
    for entry in entries:
        if entry["type"] == "run" and entry["record"]["run_id"] not in runs:
            key = of_preflight.get(entry["record"]["preflight_sha256"])
            runs[entry["record"]["run_id"]] = (entry["record"]["run_id"] if clean.get(key)
                                               else "withheld-run-%d" % (len(runs) + 1))
    return candidates, runs, sum(not ok for ok in clean.values())


def loss_points(trainer_state_bytes, expected_sha256):
    """Recorded ``(step, loss)`` points from trainer state bytes bound by digest."""
    if hashlib.sha256(trainer_state_bytes).hexdigest() != expected_sha256:
        raise GraphError("trainer state bytes do not match the recorded digest")
    try:
        state = json.loads(trainer_state_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise GraphError("trainer state is not JSON") from None
    history = state.get("log_history") if isinstance(state, dict) else None
    if not isinstance(history, list) or type(state.get("global_step")) is not int:
        raise GraphError("trainer state has no log history")
    points, previous = [], 0
    for row in history:
        if not isinstance(row, dict) or "loss" not in row:
            continue
        step, loss = row.get("step"), row["loss"]
        if type(step) is not int or not previous < step <= state["global_step"]:
            raise GraphError("loss steps must increase within the recorded global step")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise GraphError("recorded loss must be a finite number")
        points.append({"step": step, "loss": loss})
        previous = step
    if len(points) > MAX_LOSS_POINTS:
        raise GraphError("too many loss points for one series")
    return state["global_step"], points


def build(entries, *, observed_at, public_ids=(), max_age_s=3_600):
    """Return the lineage graph for verified ledger ``entries``."""
    entries = _entries(entries)
    if not isinstance(observed_at, str) or not STAMP.fullmatch(observed_at):
        raise GraphError("invalid observed_at")
    if type(max_age_s) is not int or not 60 <= max_age_s <= 31 * 86_400:
        raise GraphError("invalid max_age_s")
    public = {name.casefold() for name in public_ids}
    candidates, run_names, hidden = _public_names(entries, public_ids)
    nodes, edges = {}, []
    withheld = {"withheld_repositories": 0, "withheld_candidates": hidden, "unlinked_reviews": 0}
    subjects = {}
    aliases = {}

    def name_of(repo_id):
        if repo_id.casefold() in public:
            return repo_id
        if repo_id not in aliases:
            aliases[repo_id] = "withheld-%d" % (len(aliases) + 1)
            withheld["withheld_repositories"] += 1
        return aliases[repo_id]

    def node(identity, kind, label, state, at, **detail):
        if identity in nodes:
            return
        nodes[identity] = {"id": identity, "kind": kind, "label": label, "state": state,
                           "observed_at": at,
                           "detail": {k: v for k, v in sorted(detail.items()) if v is not None}}

    def edge(source, target, kind):
        item = {"source": source, "target": target, "kind": kind}
        if item not in edges:
            edges.append(item)

    def revision(repo_id, rev):
        visible = repo_id.casefold() in public
        return name_of(repo_id) + "@" + (rev if visible else "withheld")

    recipe_of, run_state, run_preflight, checkpoints = {}, {}, {}, {}
    candidate_of, evaluations = {}, []
    for entry in entries:
        kind, record, at = entry["type"], entry["record"], entry["record"].get("at")
        if kind == "preflight":
            pre = record["preflight"]
            pid = "preflight:" + pre["preflight_sha256"]
            binding = pre.get("dataset_binding")
            lane, candidate = candidates[(pre["lane"], pre["candidate_id"])]
            named = (lane, candidate) == (pre["lane"], pre["candidate_id"])
            title = binding["recipe_id"] if binding and named else candidate
            # One node per preflight: a held and a ready preflight of one recipe stay apart.
            recipe = "recipe:" + title + "@" + pre["preflight_sha256"]
            recipe_of[pre["preflight_sha256"]] = subjects[pre["preflight_sha256"]] = recipe
            candidate_of[pre["preflight_sha256"]] = (pre["lane"], pre["candidate_id"])
            node(recipe, "recipe", title, pre["state"], at,
                 lane=lane, candidate=candidate,
                 preflight_sha256=pre["preflight_sha256"],
                 binding_sha256=binding["binding_sha256"] if binding else None,
                 config_sha256=pre.get("config_sha256"),
                 seed=str(pre["seed"]) if pre.get("seed") is not None else None,
                 hold_reasons=(", ".join(pre["reasons"])[:600]) or None,
                 next_action=pre["next_action"]["text"], launch_authorized="no")
            if pre.get("base"):
                base = "base:" + revision(pre["base"]["repo_id"], pre["base"]["revision"])
                node(base, "base", base.split(":", 1)[1].split("@")[0], "PINNED", at,
                     approval_evidence_sha256=pre["base"].get("approval_evidence_sha256"))
                edge(base, recipe, "BASE_OF")
            else:
                node("base:unpinned:" + pid, "base", "base not pinned", "UNAVAILABLE", None)
                edge("base:unpinned:" + pid, recipe, "BASE_OF")
            if pre.get("tokenizer"):
                tok = "tokenizer:" + revision(pre["tokenizer"]["repo_id"],
                                              pre["tokenizer"]["revision"])
                node(tok, "tokenizer", tok.split(":", 1)[1].split("@")[0], "PINNED", at)
                edge(tok, recipe, "TOKENIZER_OF")
            if binding:
                for side, link in (("training", "TRAINS"), ("heldout", "HELD_OUT_FROM")):
                    for ref in binding[side]:
                        repo = ref["dataset"].split(":", 1)[1]
                        # A split name of a withheld dataset is withheld too; its role is enough.
                        split = ref["split"] if repo.casefold() in public else ref["role"]
                        did = ("dataset:" + revision(repo, ref["revision"]) + "#" + split
                               + "@" + ref["commitment_sha256"][:16])
                        node(did, "dataset_revision", (name_of(repo) + " / " + split)[:200],
                             "BOUND", at, role=ref["role"],
                             commitment_sha256=ref["commitment_sha256"])
                        edge(did, recipe, link)
            else:
                node("dataset:unbound:" + pid, "dataset_revision", "no dataset binding",
                     "UNAVAILABLE", None)
                edge("dataset:unbound:" + pid, recipe, "TRAINS")
        elif kind == "run":
            rid = "run:" + run_names[record["run_id"]]
            run_state[record["run_id"]] = record["status"]
            run_preflight.setdefault(record["run_id"], record["preflight_sha256"])
            if rid in nodes:
                nodes[rid]["state"] = record["status"]
                nodes[rid]["observed_at"] = at
                if record["failure"]:
                    nodes[rid]["detail"]["last_failure"] = record["failure"]
                    nodes[rid]["detail"]["failures"] = nodes[rid]["detail"].get("failures", 0) + 1
            else:
                node(rid, "run", run_names[record["run_id"]], record["status"], at,
                     scheduler_job="recorded" if record["scheduler_job_id"] else "not recorded")
                recipe = recipe_of.get(record["preflight_sha256"])
                if recipe is None:
                    raise GraphError("run names a preflight the ledger does not hold")
                edge(recipe, rid, "LAUNCHED_AS")
        elif kind == "checkpoint":
            cid = "checkpoint:" + record["manifest_sha256"]
            checkpoints.setdefault(record["run_id"], []).append(record)
            node(cid, "checkpoint", "step %d" % record["step"], "RECORDED", at,
                 step=record["step"], manifest_sha256=record["manifest_sha256"],
                 parent_checkpoint_sha256=record["parent_checkpoint_sha256"],
                 trainer_state_sha256=record["trainer_state_sha256"])
            parent = record["parent_checkpoint_sha256"]
            subjects[record["manifest_sha256"]] = cid
            edge("checkpoint:" + parent if parent else "run:" + run_names[record["run_id"]], cid,
                 "RESUMED_INTO" if parent else "CHECKPOINTED")
        elif kind == "evaluation":
            eid = "evaluation:" + entry["entry_hash"]
            node(eid, "evaluation",
                 ("independent" if record["independent"] else "self-reported") + " evaluation",
                 record["status"] if record["independent"] or record["status"] == "FAILED"
                 else "REPORTED", at,
                 evaluator=record["evaluator_id"], evaluator_sha256=record["evaluator_sha256"],
                 scorer=record["scorer_id"], scorer_sha256=record["scorer_sha256"],
                 heldout_commitment_sha256=record["heldout_commitment_sha256"],
                 metrics=len(record["results"]))
            edge("checkpoint:" + record["checkpoint_manifest_sha256"], eid, "EVALUATED_AS")
            evaluations.append((eid, record["run_id"]))
        elif kind == "release_decision":
            lane, candidate = candidates[(record["lane"], record["candidate_id"])]
            lid = "release:" + lane + "/" + candidate
            gates_sha = record["gates"]["gates_sha256"]
            subjects[gates_sha] = lid
            state = {"QUALIFIED_BY_OWNER": "QUALIFIED"}.get(record["decision"], record["decision"])
            if lid in nodes:
                nodes[lid]["state"], nodes[lid]["observed_at"] = state, at
                nodes[lid]["detail"].update(gates_sha256=gates_sha,
                                            next_action=record["gates"]["next_action"]["text"])
            else:
                node(lid, "release", candidate, state, at, lane=lane, gates_sha256=gates_sha,
                     next_action=record["gates"]["next_action"]["text"])
            subject = (record["lane"], record["candidate_id"])
            linked = [eid for eid, run_id in evaluations
                      if candidate_of.get(run_preflight.get(run_id)) == subject]
            for eid in linked:
                edge(eid, lid, "CONSIDERED_FOR")
            if not linked:
                # No evaluation of this candidate is on record: the decision hangs off the recipe.
                for sha, named in sorted(candidate_of.items()):
                    if named == subject:
                        edge(recipe_of[sha], lid, "DECIDED_WITHOUT_EVALUATION")
        elif kind == "review":
            target = subjects.get(record["subject_sha256"])
            if target is None:
                withheld["unlinked_reviews"] += 1
                continue
            vid = "review:" + entry["entry_hash"]
            own = record["reviewer"].casefold() == record["author"].casefold()
            node(vid, "review", "author's own review" if own else "independent review",
                 "SELF_REVIEW" if own else record["decision"], at, decision=record["decision"],
                 subject_sha256=record["subject_sha256"])
            edge(target, vid, "REVIEWED_AS")
        elif kind == "signal":
            sid = "signal:" + record["kind"].lower()
            nodes.pop(sid, None)  # the latest observation of each signal is the one shown
            node(sid, "signal", record["kind"].lower().replace("_", " "), "REPORTED", at,
                 value=record["value"], source=record["source"],
                 meaning="separate signal; not training progress")

    for run_id, status in sorted(run_state.items()):
        recorded = checkpoints.get(run_id, [])
        pid = "progress:" + run_names[run_id]
        if recorded:
            node(pid, "progress", "checkpoint evidence", "MEASURED", None,
                 checkpoints=len(recorded), last_step=recorded[-1]["step"], run_status=status)
        else:
            node(pid, "progress", "no trainer evidence", "UNAVAILABLE", None, run_status=status)
        edge("run:" + run_names[run_id], pid, "PROGRESS_EVIDENCE")

    if len(nodes) > MAX_NODES or len(edges) > MAX_EDGES:
        raise GraphError("graph too large for one view")
    for item in edges:
        if item["source"] not in nodes or item["target"] not in nodes:
            raise GraphError("edge names a missing node")
    return {"schema": GRAPH_SCHEMA, "scope": SCOPE, "domain": DOMAIN, "observed_at": observed_at,
            "max_age_s": max_age_s, "withheld": withheld,
            "nodes": [nodes[key] for key in sorted(nodes)],
            "edges": sorted(edges, key=lambda e: (e["source"], e["target"], e["kind"]))}


def build_evidence(entries, *, observed_at, trainer_states=None, public_ids=()):
    """Loss series and held-out results for charts. ``trainer_states`` maps run id to bytes."""
    entries = _entries(entries)
    if not isinstance(observed_at, str) or not STAMP.fullmatch(observed_at):
        raise GraphError("invalid observed_at")
    trainer_states = dict(trainer_states or {})
    run_names = _public_names(entries, public_ids)[1]
    last_checkpoint, statuses, heldout = {}, {}, []
    for entry in entries:
        record = entry["record"]
        if entry["type"] == "run":
            statuses[record["run_id"]] = record["status"]
        elif entry["type"] == "checkpoint":
            last_checkpoint[record["run_id"]] = record
        elif entry["type"] == "evaluation":
            heldout.append({
                "run_id": run_names[record["run_id"]], "evaluation": entry["entry_hash"][:16],
                "independent": record["independent"], "status": record["status"],
                "heldout_commitment_sha256": record["heldout_commitment_sha256"],
                "scorer_id": record["scorer_id"], "scorer_sha256": record["scorer_sha256"],
                "results": sorted(({"metric": r["metric"], "value": r["value"], "n": r["n"],
                                    "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
                                   for r in record["results"]), key=lambda r: r["metric"]),
            })
    runs = []
    for run_id in sorted(statuses):
        checkpoint = last_checkpoint.get(run_id)
        digest = checkpoint["trainer_state_sha256"] if checkpoint else None
        raw = trainer_states.pop(run_id, None)
        series = {"run_id": run_names[run_id], "run_status": statuses[run_id],
                  "trainer_state_sha256": digest, "global_step": None, "points": [],
                  "state": "NO_TRAINER_EVIDENCE"}
        if raw is not None:
            if digest is None:
                raise GraphError("trainer state supplied for a run with no bound digest")
            series["global_step"], series["points"] = loss_points(raw, digest)
            series["state"] = "MEASURED" if series["points"] else "NO_LOSS_RECORDED"
        elif digest is not None:
            series["state"] = "TRAINER_STATE_NOT_SUPPLIED"
        runs.append(series)
    if trainer_states:
        raise GraphError("trainer state supplied for a run the ledger does not hold")
    return {"schema": EVIDENCE_SCHEMA, "observed_at": observed_at,
            "note": "Recorded training loss is not held-out performance. No smoothing and no "
                    "invented observations.",
            "loss": runs, "heldout": heldout}
