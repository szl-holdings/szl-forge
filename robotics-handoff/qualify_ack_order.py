"""Audit the order of matched, visible issue/ack pairs on a shared synthetic clock."""
import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from qualify_shift import FAMILIES, N_PER_FAMILY, make_case
from replay import moment, summarize
from vendor.szl_khipu.order import seq_strictly_increasing

ROOT = Path(__file__).resolve().parent
ORDER = ROOT / "vendor" / "szl_khipu"
FIELDS = (
    "records", "observed_issues", "observed_acks", "matched_pairs", "ack_strictly_later",
    "same_millisecond", "ack_earlier", "issue_without_matching_ack", "ack_without_matching_issue",
    "earliest_visible_with_ack", "earliest_with_ack_same_timestamp",
)


def pair_counts(record):
    """Use ID and endpoint roles to match events before comparing clock readings."""
    summary = summarize(record)
    origin = moment(summary["handoff"]["at"])
    issues, acks = {}, {}
    for event in record["command_audit"]["events"]:
        tick = (moment(event["at"]) - origin) // timedelta(milliseconds=1)
        if tick < 0:
            continue
        if event["kind"] == "issued" and event["source"] == record["remote_source"]:
            issues[event["id"]] = tick
        elif event["kind"] == "receipt_ack" and event["source"] == record["receiver"]:
            acks[event["id"]] = tick
    common = sorted(issues.keys() & acks.keys())
    counts = Counter(dict.fromkeys(FIELDS, 0))
    counts.update(records=1, observed_issues=len(issues), observed_acks=len(acks),
                  matched_pairs=len(common), issue_without_matching_ack=len(issues) - len(common),
                  ack_without_matching_issue=len(acks) - len(common))
    unresolved = []
    for request in common:
        start, end = issues[request], acks[request]
        if seq_strictly_increasing([start, end]):
            counts["ack_strictly_later"] += 1
        elif start == end:
            counts["same_millisecond"] += 1
            unresolved.append(request)
        else:
            counts["ack_earlier"] += 1
    first = summary["earliest_visible_remote_issue"]
    if first and first["receipt_ack_at"] is not None:
        counts["earliest_visible_with_ack"] = 1
        counts["earliest_with_ack_same_timestamp"] = int(first["id"] in unresolved)
    return counts, unresolved


def evaluate(frozen):
    """Match each regenerated record and the length-framed corpus to the frozen digests."""
    reference = {(r["family"], r["scenario"]): r["sha256"] for r in frozen["cases"]}
    if len(reference) != len(frozen["cases"]):
        raise ValueError("Duplicate frozen scenario key")
    corpus_hash = sha256()
    same_ticks = []
    totals = Counter()
    groups = {}
    for family in FAMILIES:
        group = Counter()
        for index in range(N_PER_FAMILY):
            record, _ = make_case(family, index)
            raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if reference.pop((family, index), None) != sha256(raw).hexdigest():
                raise ValueError(f"Frozen scenario mismatch: {family}/{index}")
            corpus_hash.update(len(raw).to_bytes(8, "big") + raw)
            counts, unresolved = pair_counts(record)
            group.update(counts)
            if unresolved:
                same_ticks.append({"family": family, "scenario": index, "request_ids": unresolved})
        totals.update(group)
        groups[family] = dict(group)
    if reference or corpus_hash.hexdigest() != frozen["generated_input_sha256"]:
        raise ValueError("Frozen corpus mismatch")
    fixtures = {}
    for path in sorted((ROOT / "fixtures").glob("*.json")):
        data = path.read_bytes()
        record = json.loads(data)
        counts, _ = pair_counts(record)
        fixtures[path.name] = {"file_sha256": sha256(data).hexdigest(), "counts": dict(counts),
                               "first_evidence": summarize(record)["first_remote_issue"]["state"]}
    return {
        "schema": "szl.handoff-ack-order/v1",
        "scope": "Read-only timing qualification of visible, source-matched records on one synthetic clock.",
        "matching": "Within one post-handoff window, match a remote-source issue and designated receiver acknowledgment by request ID.",
        "resolution": "Millisecond. Equal readings leave strict time order unresolved. Either endpoint may be missing from the audit.",
        "authority": "Clock readings and receipt acknowledgments provide no evidence of physical execution.",
        "checker": "szl_khipu.formulas.seq_strictly_increasing",
        "checker_fragment_sha256": json.loads((ORDER / "source.json").read_text())["fragment_sha256"],
        "shift_corpus_sha256": corpus_hash.hexdigest(), "counts": dict(totals),
        "families": groups, "same_millisecond_cases": same_ticks, "fixtures": fixtures,
    }


def encoded(report):
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="Write the generated timing report")
    group.add_argument("--verify", type=Path, help="Verify that this report reproduces byte for byte")
    args = parser.parse_args()
    report = evaluate(json.loads((ROOT / "shift_report.json").read_bytes()))
    payload = encoded(report)
    if args.verify is not None and args.verify.read_bytes() != payload:
        parser.exit(1, "Timing report does not match the frozen corpus.\n")
    if args.output is not None:
        args.output.write_bytes(payload)
    print(json.dumps({"shift_corpus_sha256": report["shift_corpus_sha256"], **report["counts"]}))
