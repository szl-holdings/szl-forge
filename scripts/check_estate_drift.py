#!/usr/bin/env python3
"""Compare a fresh estate manifest against the committed baseline.

A drift check is only useful if it distinguishes the two reasons a manifest
changes. Losing an asset or losing metadata is a regression: evidence that
existed stopped existing. Gaining an asset or re-pinning a revision is the
estate moving, which is worth reporting but must not fail a scheduled job that
nobody is watching.

Verdicts:
  UNCHANGED       no difference
  GROWTH          assets added, or revisions re-pinned; reported, exit 0
  REGRESSION      assets removed, or metadata/revision lost; exit 2
  INCOMPLETE      collection did not complete; exit 2
  COLLECTION_FAULT a vanished asset still answers anonymously: the collector
                  missed it, so nothing was lost; exit 2
  SCOPE_NARROWED  assets stopped answering anonymously but still exist: the Hub
                  visibility narrowed, which a reviewed baseline refresh records;
                  warning, exit 0

A disappearance is not self-describing. Probing the vanished assets makes the
verdict evidence instead of a guess: 200 means the collector missed a visible
asset, 401/403 means it became private, 404 means it is gone.

Baseline shape (publishing/estate-manifest-baseline.json):
  {"schema": "szl.estate-drift-baseline/v1", "scope", "captured_at",
   "counts": {...},
   "assets": [{"type": "model", "asset": "SZLHOLDINGS/x", "hub_revision": "<sha|null>"}, ...],
   "private_assets": [{"type": "kernel", "asset": "SZLHOLDINGS/y"}, ...]}

"assets" is what anonymous collection observes. "private_assets" is what it
cannot observe but must not forget: 14 kernel-hub artifacts went private on
2026-12-14 and vanished from anonymous listings. Dropping them from the baseline
would delete the only record that a deletion needs to be compared against, so a
refresh carries them forward, and only after probing confirms each is private. A
404 during carry-forward refuses the refresh.

Assets are records rather than a name->revision map on purpose. Several estate
dataset names end in "-sft-api-vN"; as JSON map keys they read as credential
assignments to a secret scanner, which flagged seven false positives on the
first version of this file. Records keep the manifest scannable instead of
allowlisting it.

Stdlib only. Writes a receipt, never overwrites an existing one.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

BASELINE_SCHEMA = "szl.estate-drift-baseline/v1"
# A wholesale disappearance is a collection fault far more often than a real
# deletion: on 2026-12-14 a CI run observed 0 models, 0 datasets, 0 kernels and
# 73 of 86 spaces yet reported every namespace COMPLETE. Reporting that as
# REGRESSION sends someone hunting for deleted assets that were never deleted.
COLLAPSE_RATIO = 0.5
# A handful of removals is a normal reviewed deletion even on a tiny baseline,
# so the ratio alone must not accuse a small estate of collapsing.
COLLAPSE_MIN_REMOVED = 5
# Every removal is probed, not just a collapse: on 2026-12-14 the real event was
# 40 of 534 assets at 7.5%, which never reached the collapse threshold and so was
# reported as loss without a single probe. The ceiling only bounds the request
# count; a partial sample may not downgrade the verdict, because the unprobed
# remainder could hold the deleted asset.
# The ceiling must exceed the whole baseline: visibility churn moved 169 assets
# out of anonymous view in nine hours on 2026-12-14, and an unprobed remainder
# cannot be cleared.
PROBE_CEILING = 600
# An asset that answers 200 now only proves the collector missed it when the
# probe is contemporaneous with the collection. Probing an artifact replayed
# hours later says something about the Hub, not about that run.
PROBE_FRESH_SECONDS = 300
PROBE_USER_AGENT = "szl-estate-drift/1 (+https://github.com/szl-holdings/szl-forge)"
PROBE_APIS = {"model": "models", "dataset": "datasets", "space": "spaces", "kernel": "kernels"}
RECEIPT_SCHEMA = "szl.estate-drift-receipt/v1"
TYPES = ("model", "dataset", "space", "kernel")


def load_json(path, label):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise SystemExit(f"{label}: UNREADABLE ({type(error).__name__})")
    except json.JSONDecodeError:
        raise SystemExit(f"{label}: NOT_JSON")


def baseline_from_manifest(manifest, private_assets=()):
    """Compact projection: identity plus revision, not the whole row set."""
    records, seen = [], set()
    for row in manifest["rows"]:
        key = f"{row['type']}/{row['asset']}"
        if key in seen:
            raise SystemExit("baseline: DUPLICATE_TYPED_IDENTITY")
        seen.add(key)
        records.append({"type": row["type"], "asset": row["asset"],
                        "hub_revision": row["hub_revision"]})
    records.sort(key=lambda record: (record["type"], record["asset"]))
    carried = sorted({(key.split("/", 1)[0], key.split("/", 1)[1]) for key in private_assets})
    return {
        "schema": BASELINE_SCHEMA,
        "scope": manifest.get("collection_scope"),
        "captured_at": manifest.get("generated_at"),
        "counts": manifest.get("counts"),
        "assets": records,
        "private_assets": [{"type": kind, "asset": asset} for kind, asset in carried],
    }


def validate_baseline(baseline):
    if baseline.get("schema") != BASELINE_SCHEMA:
        raise SystemExit("baseline: UNRECOGNIZED_SCHEMA")
    records = baseline.get("assets")
    if not isinstance(records, list) or not records:
        raise SystemExit("baseline: ASSET_RECORD_LIST_REQUIRED")
    assets = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"type", "asset", "hub_revision"}:
            raise SystemExit("baseline: MALFORMED_ASSET_RECORD")
        if record["type"] not in TYPES or not isinstance(record["asset"], str):
            raise SystemExit("baseline: UNKNOWN_ASSET_TYPE")
        key = f"{record['type']}/{record['asset']}"
        if key in assets:
            raise SystemExit("baseline: DUPLICATE_TYPED_IDENTITY")
        revision = record["hub_revision"]
        if revision is not None and not isinstance(revision, str):
            raise SystemExit("baseline: REVISION_MUST_BE_STRING_OR_NULL")
        assets[key] = revision
    return assets


def probe_hub_visibility(asset_type, asset_id, timeout=20):
    """Ask the Hub whether a vanished asset is visible, private, or gone."""
    url = f"https://huggingface.co/api/{PROBE_APIS[asset_type]}/{asset_id}"
    request = urllib.request.Request(url, headers={"User-Agent": PROBE_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return "visible"
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            return "private"
        if error.code == 404:
            return "gone"
        return "unknown"
    except (OSError, ValueError):
        return "unknown"


def manifest_age_seconds(manifest, now=None):
    """How old the collection is, or None when it does not say."""
    generated = manifest.get("generated_at")
    if not isinstance(generated, str):
        return None
    try:
        captured = dt.datetime.fromisoformat(generated)
    except ValueError:
        return None
    if captured.tzinfo is None:
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    return max(0, int((now - captured).total_seconds()))


def classify_removals(removed, probe, limit=PROBE_CEILING):
    """Probe the vanished assets. A probe never decides the verdict by raising."""
    sample = removed[:limit]
    tally = {"sampled": len(sample), "unprobed": len(removed) - len(sample),
             "complete": len(sample) == len(removed),
             "visible": 0, "private": 0, "gone": 0, "unknown": 0}
    for key in sample:
        asset_type, asset_id = key.split("/", 1)
        try:
            conclusion = probe(asset_type, asset_id)
        except (OSError, ValueError, KeyError, TypeError):
            conclusion = "unknown"
        if conclusion not in ("visible", "private", "gone"):
            conclusion = "unknown"
        tally[conclusion] += 1
    return tally


def removal_verdict(sample):
    """Precedence follows strength of evidence about what happened."""
    if sample["gone"]:
        return "REGRESSION"
    if sample["visible"]:
        return "COLLECTION_FAULT" if sample["fresh"] else "INCOMPLETE"
    if sample["unknown"] or not sample["complete"]:
        return "INCOMPLETE"
    if sample["private"]:
        return "SCOPE_NARROWED"
    return "INCOMPLETE"


def baseline_expected_private(baseline):
    """Assets the baseline knows are hidden from anonymous collection."""
    records = baseline.get("private_assets") or []
    if not isinstance(records, list):
        raise SystemExit("baseline: PRIVATE_ASSET_LIST_REQUIRED")
    keys = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != {"type", "asset"}:
            raise SystemExit("baseline: MALFORMED_PRIVATE_ASSET_RECORD")
        if record["type"] not in TYPES or not isinstance(record["asset"], str):
            raise SystemExit("baseline: UNKNOWN_ASSET_TYPE")
        keys.add(f"{record['type']}/{record['asset']}")
    return keys


def compare(baseline_assets, manifest, probe=None, sample_limit=PROBE_CEILING, now=None,
            expected_private=frozenset()):
    """Separate loss from movement. Nothing here is inferred from counts."""
    current = {}
    for row in manifest["rows"]:
        current[f"{row['type']}/{row['asset']}"] = row["hub_revision"]
    added = sorted(set(current) - set(baseline_assets))
    vanished = sorted((set(baseline_assets) | set(expected_private)) - set(current))
    removed = [key for key in vanished if key not in expected_private]
    hidden = [key for key in vanished if key in expected_private]
    repinned = sorted(
        key for key in set(current) & set(baseline_assets)
        if current[key] != baseline_assets[key]
    )
    revoked = sorted(
        key for key in set(current) & set(baseline_assets)
        if current[key] is None and baseline_assets[key] is not None
    )
    metadata_unavailable = manifest["counts"].get("metadata_unavailable")
    incomplete = manifest.get("inventory_state") != "COMPLETE_OBSERVED_SCOPE"
    collapsed = (bool(baseline_assets)
                 and len(removed) >= COLLAPSE_MIN_REMOVED
                 and len(removed) / len(baseline_assets) >= COLLAPSE_RATIO)
    age = manifest_age_seconds(manifest, now)
    visibility = None
    if (removed or hidden) and probe:
        visibility = classify_removals(removed, probe, sample_limit)
        visibility["manifest_age_seconds"] = age
        visibility["fresh"] = age is not None and age <= PROBE_FRESH_SECONDS
        visibility["hidden_sampled"] = visibility["hidden_gone"] = 0
        visibility["hidden_private"] = visibility["hidden_visible"] = 0
        visibility["hidden_unknown"] = 0
        if hidden:
            checked = classify_removals(hidden, probe, sample_limit)
            visibility["hidden_sampled"] = checked["sampled"]
            visibility["hidden_gone"] = checked["gone"]
            visibility["hidden_private"] = checked["private"]
            visibility["hidden_visible"] = checked["visible"]
            visibility["hidden_unknown"] = checked["unknown"]
    hidden_gone = visibility["hidden_gone"] if visibility else 0
    if incomplete or not isinstance(metadata_unavailable, int) or metadata_unavailable:
        verdict = "INCOMPLETE"
    elif revoked:
        verdict = "REGRESSION"
    elif hidden_gone:
        verdict = "REGRESSION"
    elif visibility is not None and removed:
        verdict = removal_verdict(visibility)
    elif collapsed:
        verdict = "INCOMPLETE"
    elif removed:
        verdict = "REGRESSION"
    elif added or repinned:
        verdict = "GROWTH"
    else:
        verdict = "UNCHANGED"
    return {
        "verdict": verdict,
        "added": added,
        "removed": removed,
        "hidden_expected": hidden,
        "repinned": repinned,
        "revision_revoked": revoked,
        "metadata_unavailable": metadata_unavailable,
        "inventory_state": manifest.get("inventory_state"),
        "current_counts": manifest.get("counts"),
        "collapse_suspected": collapsed,
        "visibility_sample": visibility,
        "removed_ratio": round(len(removed) / len(baseline_assets), 4) if baseline_assets else None,
    }


def carry_forward_private(previous, manifest):
    """An asset the new collection cannot see is carried only if it is private.

    A refresh must never bury a deletion: 404 refuses the refresh, and so does an
    asset that answers 200 (the collection is then wrong or stale, not the
    baseline).
    """
    current = {f"{row['type']}/{row['asset']}" for row in manifest["rows"]}
    previous_keys = set(validate_baseline(previous)) | baseline_expected_private(previous)
    carried, refusals = set(), []
    for key in sorted(previous_keys - current):
        asset_type, asset_id = key.split("/", 1)
        conclusion = probe_hub_visibility(asset_type, asset_id)
        if conclusion == "private":
            carried.add(key)
        else:
            refusals.append(f"{key}={conclusion}")
    if refusals:
        raise SystemExit("refresh: REFUSED, unresolved assets: " + ", ".join(refusals[:10]))
    return carried


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default="publishing/estate-manifest-baseline.json")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True, help="new drift receipt; never overwritten")
    ap.add_argument("--probe-visibility", action="store_true",
                    help="probe vanished assets to separate a collection fault from a "
                         "visibility change from a real deletion")
    ap.add_argument("--carry-forward", metavar="PATH",
                    help="with --refresh-baseline: keep assets the new collection cannot see, "
                         "but only after probing them private")
    ap.add_argument("--refresh-baseline", metavar="PATH",
                    help="write a new baseline from --manifest instead of comparing")
    args = ap.parse_args(argv)

    manifest = load_json(args.manifest, "manifest")
    receipt = Path(args.output)
    if receipt.exists():
        ap.error("output already exists; choose a new drift receipt")

    if args.refresh_baseline:
        target = Path(args.refresh_baseline)
        if target.exists():
            ap.error("baseline already exists; review the change instead of overwriting it")
        carry = set()
        if args.carry_forward:
            carry = carry_forward_private(
                load_json(args.carry_forward, "carry-forward baseline"), manifest)
        target.write_text(
            json.dumps(baseline_from_manifest(manifest, carry), indent=1, sort_keys=True) + "\n",
            encoding="utf-8")
        print(f"baseline written -> {target}")
        return 0

    baseline = load_json(args.baseline, "baseline")
    assets = validate_baseline(baseline)
    expected_private = baseline_expected_private(baseline)
    result = compare(assets, manifest,
                     probe=probe_hub_visibility if args.probe_visibility else None,
                     expected_private=expected_private)
    result.update({
        "schema": RECEIPT_SCHEMA,
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_captured_at": baseline.get("captured_at"),
        "baseline_asset_count": len(baseline["assets"]),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "policy": {
            "regression": "assets removed, or a pinned revision lost, is a failure",
            "growth": "assets added or revisions changed is reported, not failed",
            "baseline": "refreshed only by a reviewed --refresh-baseline commit",
        },
    })
    receipt.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("verdict", "added", "removed", "repinned", "revision_revoked")}, indent=1))
    print(f"drift receipt -> {receipt}")
    if result["verdict"] == "INCOMPLETE":
        sample = result["visibility_sample"]
        if sample and sample["visible"] and not sample["fresh"]:
            print(f"::error::inconclusive: {sample['visible']} probed assets answer 200 now, but "
                  f"the manifest is {sample['manifest_age_seconds']}s old, so a visibility change "
                  "since collection explains it. This says nothing about that run: re-collect and "
                  "re-compare before concluding the collector missed anything.")
        elif sample and (sample["unknown"] or not sample["complete"]):
            print(f"::error::inconclusive: {sample['unknown']} of {sample['sampled']} probes were "
                  f"unknown and {sample['unprobed']} removals went unprobed, so loss cannot be "
                  "separated from hiding.")
        elif result["collapse_suspected"]:
            print(f"::error::implausible collapse: {len(result['removed'])} of "
                  f"{len(result['removed']) + len(result['repinned'])} baseline assets were not "
                  "observed and no probe was taken. Treat it as a collection fault or a visibility "
                  "change, not a deletion, and probe before refreshing the baseline.")
        else:
            print("::error::estate collection incomplete or metadata unavailable")
        return 2
    if result["verdict"] == "COLLECTION_FAULT":
        sample = result["visibility_sample"]
        print(f"::error::not evidence of loss: {sample['visible']} of {sample['sampled']} probed "
              f"vanished assets answer anonymously right now ({sample['private']} are private, "
              f"{sample['gone']} are gone). Either the collector missed a visible asset or the "
              f"manifest predates the change to the other {len(result['removed'])}. Re-collect and "
              "re-compare before concluding anything was lost.")
        return 2
    if result["verdict"] == "SCOPE_NARROWED":
        sample = result["visibility_sample"]
        print(f"::notice::estate visibility moved: all {sample['private']} probed vanished assets "
              f"exist and are private, so the {len(result['removed'])} assets that stopped "
              "answering anonymously are not lost. Exposure is the visibility gate's question, not "
              "this one; refresh the baseline in a reviewed change to reclassify them.")
        return 0
    if result["verdict"] == "REGRESSION":
        sample = result["visibility_sample"]
        if sample and sample["gone"]:
            print(f"::error::estate lost assets: {sample['gone']} of {sample['sampled']} probed "
                  "vanished assets answer 404, so they are gone, not hidden. Review before "
                  "refreshing the baseline.")
        else:
            print("::error::estate lost assets or pinned revisions; review before refreshing the "
                  "baseline")
        return 2
    if result["verdict"] == "GROWTH":
        print("::notice::estate grew or re-pinned; refresh the baseline in a reviewed change")
    return 0


if __name__ == "__main__":
    sys.exit(main())
