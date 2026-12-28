# SPDX-License-Identifier: Apache-2.0
"""Render an offline, synthetic decision atlas from the existing OAC v2 kernel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import types

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "spaces/oac-system-health-lab/artifacts/v2"
HASHES = {
    "ops_health.py": "b0a64ff3f26ea284b0588de351ed7795a6089203b35fded0e7d82cbd4871aed9",
    "model.json": "b830a5edca271d667ab09b378dd5d3ab505d71a7e3451de8d9ca2bacfeed977c",
    "artifact_receipt.json": "442486a3b451f0ad765aac253830cdc5455bad3a34186b4cf73388cf207056f2",
}
PRESETS = (
    ("Reference", 1, 1, 0),
    ("24 h silence", 1, 1, 86400),
    ("TLS off", 1, 0, 0),
    ("Listener off", 0, 1, 0),
)
STATES = ("NO_ALERT", "ABSTAIN", "ALERT")


def kernel(root=SOURCE):
    files = {}
    for name, expected in HASHES.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 131072:
            raise ValueError("unexpected artifact path or size")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("unexpected artifact digest")
        files[name] = data
    module = types.ModuleType("atlas_kernel")
    module.__file__ = str(root / "ops_health.py")
    exec(compile(files["ops_health.py"], module.__file__, "exec"), module.__dict__)
    checked = module.OpsHealthKernel(root / "model.json", root / "artifact_receipt.json")
    # Score the verified snapshots only, even if the working tree changes.
    if checked.artifact != json.loads(files["model.json"]):
        raise ValueError("artifact changed during verification")
    return module.ArtifactScorer(json.loads(files["model.json"]))


def inputs(preset, queue, failures):
    _, listener, tls, seconds = PRESETS[preset]
    return dict(listener_running=listener, tls_enabled=tls, peer_allowlist_configured=1,
                queue_utilization=queue / 20, consecutive_failures=failures,
                seconds_since_last_success=seconds, ledger_integrity_ok=1, configuration_valid=1)


def grid():
    scorer = kernel()
    rows = []
    for index, (name, listener, tls, seconds) in enumerate(PRESETS):
        scores, labels = [], []
        for failures in range(21):
            for q in range(21):
                item = scorer.advise({"features": inputs(index, q, failures)})
                if any(v is not False for v in item["authority"].values()):
                    raise ValueError("unexpected advisory authority")
                # The decision comes directly from the unrounded kernel path.
                labels.append(str(STATES.index(item["advisory"])))
                scores.append(round(item["operator_attention_score"] * 10**12))
        rows.append(dict(name=name, listener=listener, tls=tls, seconds=seconds,
                         scores=scores, labels="".join(labels)))
    return dict(cases=rows, hashes=HASHES, states=STATES, synthetic=True,
                production_promotion_allowed=False, clinical_use_authorized=False)


def build():
    template = (HERE / "atlas.html.in").read_text(encoding="utf-8")
    if template.count("__OAC_DATA__") != 1:
        raise ValueError("expected one data slot")
    data = json.dumps(grid(), separators=(",", ":"), allow_nan=False)
    return template.replace("__OAC_DATA__", data.replace("<", "\\u003c")).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    payload = build()
    with parser.parse_args().output.open("xb") as stream:
        stream.write(payload)
    print("Synthetic atlas SHA-256", hashlib.sha256(payload).hexdigest())
