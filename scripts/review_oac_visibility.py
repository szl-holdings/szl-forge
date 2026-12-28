# SPDX-License-Identifier: Apache-2.0
"""Project a protected estate inventory onto OAC. Never request a credential or write to the Hub."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from scripts import check_estate_visibility as estate

SPACE = "space/SZLHOLDINGS/oac-system-health-lab"
V1 = "model/SZLHOLDINGS/oac-system-health-v1"
V2 = "model/SZLHOLDINGS/oac-ops-health-v2"
DATA = "dataset/SZLHOLDINGS/oac-clinical-transport-observability-synthetic"
POLICY = "publishing/estate-visibility-policy.json"
BATCH = "publishing/hf-visibility-private-{}-20261220.json"


def check_bundle(allowed, private_targets):
    # The Docker image copies artifacts/ recursively. The dataset is referenced
    # for provenance only. Its rows are not part of this image.
    bundled = {SPACE, V1, V2}
    if bundled & set(private_targets) or not bundled <= allowed:
        raise SystemExit("HOLD: unresolved public redistribution of the Space or bundled models")


def check_source(revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise SystemExit("HOLD: immutable source required")

    def at(path):
        return json.loads(subprocess.check_output(
            ["git", "show", revision + ":" + path], cwd=ROOT, timeout=15
        ))

    allowed, _ = estate.load_policy(at(POLICY))
    action, rollback = (at(BATCH.format(s)) for s in ("bulk", "rollback"))
    targets = action.get("assets")
    if not isinstance(targets, list) or targets != rollback.get("assets"):
        raise SystemExit("HOLD: inconsistent visibility records")
    for path, model in (("release.json", V1), ("release_v2.json", V2)):
        source = at("spaces/oac-system-health-lab/" + path)
        if "model/" + source["hub_model"]["repo_id"] != model:
            raise SystemExit("HOLD: changed model package")
    check_bundle(allowed, targets)


def owner_review(manifest_path):
    policy, policy_hash = estate.load_json(ROOT / POLICY, "policy")
    _, pending = estate.load_policy(policy)
    action, action_hash = estate.load_json(ROOT / BATCH.format("bulk"), "action")
    rollback, rollback_hash = estate.load_json(ROOT / BATCH.format("rollback"), "rollback")
    manifest, manifest_hash = estate.load_json(manifest_path, "manifest")
    observed, _, scope = estate.observe(manifest)
    if scope != "TOKEN_VISIBLE" or not estate.complete_inventory(manifest):
        raise SystemExit("HOLD: complete authenticated inventory required")
    try:
        generated = datetime.fromisoformat(manifest["generated_at"].replace("Z", "+00:00"))
        if generated.utcoffset() is None:
            raise ValueError
    except (KeyError, ValueError, TypeError, AttributeError):
        raise SystemExit("HOLD: observation time required") from None

    counts = estate.private_batch_counts(action, rollback, pending, observed)
    revisions = {r["type"] + "/" + r["asset"]: r["hub_revision"] for r in manifest["rows"]}
    assets = {}
    for key in (SPACE, V1, V2, DATA):
        if key not in action["assets"]:
            raise SystemExit("HOLD: the reviewed OAC scope has changed")
        state = {True: "PRIVATE", False: "PUBLIC", None: "UNOBSERVED"}[observed.get(key)]
        assets[key] = {"state": state, "hub_revision": revisions.get(key),
                       "review_by": pending[key].isoformat()}
    return {
        "schema": "szl.oac-visibility-review/v1", "state": "HOLD",
        "generated_at": generated.isoformat(), "assets": assets,
        "digests": {"manifest": manifest_hash, "policy": policy_hash,
                    "action": action_hash, "rollback": rollback_hash},
        "batch_counts": counts, "review_bundled_copies": [V1, V2],
        "publication_authorized": False, "visibility_change_authorized": False,
        "production_promotion_allowed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--check-public-bundle", action="store_true")
    parser.add_argument("--source-revision")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.check_public_bundle:
        if args.output:
            parser.error("the bundle check produces no inventory")
        return check_source(args.source_revision)
    if args.source_revision or not args.output or os.name != "posix":
        parser.error("owner review requires a new output on a POSIX owner-controlled volume")
    doc = owner_review(args.manifest)
    try:
        with open(args.output, "x", encoding="utf-8",
                  opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
            json.dump(doc, handle, sort_keys=True, indent=2)
            handle.write("\n")
    except OSError:
        raise SystemExit("HOLD: cannot create owner-only review") from None
    print("Owner review created. HOLD. No changes authorized.")


if __name__ == "__main__":
    main()
