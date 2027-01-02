# SPDX-License-Identifier: Apache-2.0
"""Build the training lineage dashboard folder from one ledger file. Local files only.

    python training/build_dashboard.py --ledger ledger.jsonl --out build/dashboard \
        --observed-at 2026-12-29T12:00:00Z --public-id SZLHOLDINGS/example \
        --trainer-state run-1=path/to/trainer_state.json

Writes graph.json and evidence.json next to a copy of the page. It uploads and
publishes nothing, and refuses a ledger whose chain does not verify.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (str(HERE.parent), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import lineage_graph  # noqa: E402
from lineage.chained_ledger import ChainedLedger  # noqa: E402

PAGE = ("app.mjs", "charts.mjs", "evidence-graph.mjs", "index.html", "style.css")


def build(ledger, out, *, observed_at, public_ids=(), trainer_states=None):
    """Write the dashboard to ``out``, which must be empty or absent."""
    ledger, out = Path(ledger), Path(out)
    if not ledger.is_file():
        raise SystemExit("no ledger file at " + str(ledger))
    entries, index, reason = ChainedLedger(ledger).read()
    if index != -1:
        raise SystemExit("ledger chain is broken at entry %d: %s" % (index, reason))
    if out.exists() and any(out.iterdir()):
        raise SystemExit("output folder is not empty")
    graph = lineage_graph.build(entries, observed_at=observed_at, public_ids=public_ids)
    evidence = lineage_graph.build_evidence(entries, observed_at=observed_at,
                                            trainer_states=trainer_states, public_ids=public_ids)
    out.mkdir(parents=True, exist_ok=True)
    for name in PAGE:
        shutil.copyfile(HERE / "dashboard" / name, out / name)
    (out / "graph.json").write_bytes(lineage_graph.canonical_bytes(graph))
    (out / "evidence.json").write_bytes(lineage_graph.canonical_bytes(evidence))
    return graph, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the training lineage dashboard folder from one ledger file.")
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--observed-at", required=True, help="UTC, YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--public-id", action="append", default=[], help="repository safe to name")
    parser.add_argument("--trainer-state", action="append", default=[], metavar="RUN=PATH")
    args = parser.parse_args(argv)
    states = {}
    for item in args.trainer_state:
        run_id, sep, path = item.partition("=")
        if not sep:
            parser.error("--trainer-state takes RUN=PATH")
        states[run_id] = Path(path).read_bytes()
    graph, _ = build(args.ledger, args.out, observed_at=args.observed_at,
                     public_ids=args.public_id, trainer_states=states)
    print("wrote %d nodes and %d links to %s" % (len(graph["nodes"]), len(graph["edges"]), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
