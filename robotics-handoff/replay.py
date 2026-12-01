#!/usr/bin/env python3
"""Offline replay for the SZL synthetic handoff example. Python 3.8+ standard library."""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")


def moment(value):
    if not isinstance(value, str) or not STAMP.fullmatch(value):
        raise ValueError("Expected a UTC timestamp with millisecond precision")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def capture(section, window):
    """Return ordered events and checked half-open gaps within a declared window."""
    if section["capture"] != "event-driven":
        raise ValueError("Only event-driven capture is supported")
    gaps = []
    for item in section["gaps"]:
        start, end = moment(item["start"]), moment(item["end"])
        if not window[0] <= start < end <= window[1]:
            raise ValueError("Gap outside the capture window or inverted")
        gaps.append((start, end))
    observed = []
    for row in section["events"]:
        instant = moment(row["at"])
        if not window[0] <= instant < window[1]:
            raise ValueError("Event outside the capture window")
        if any(start <= instant < end for start, end in gaps):
            raise ValueError("Event falls inside a declared gap on the same channel")
        observed.append((instant, row))
    return sorted(observed, key=lambda pair: pair[0]), gaps


def summarize(record):
    if record["format"] != "szl.synthetic-handoff.v1" or record["synthetic"] is not True:
        raise ValueError("Expected this demonstration's synthetic format")
    left, right = (moment(record["window"][key]) for key in ("start", "end"))
    if left >= right:
        raise ValueError("Empty or inverted window")
    control, control_gaps = capture(record["control"], (left, right))
    commands, gaps = capture(record["command_audit"], (left, right))
    if len(control) != 2 or control_gaps:
        raise ValueError("Expected a continuous mode log with one initial state and one transition")
    initial_at, initial = control[0]
    transition_at, transition = control[1]
    if (initial_at != left or initial["kind"] != "state" or initial["mode"] != "autonomous"
            or transition_at <= left or transition["kind"] != "transition"
            or (transition["from"], transition["to"]) != ("autonomous", "remote")):
        raise ValueError("Expected a recorded autonomous-to-remote transition")
    seen = set()
    for _, row in commands:
        kind = row["kind"]
        if kind not in ("issued", "receipt_ack") or not row["id"] or not row["source"]:
            raise ValueError("Unknown or incomplete audit event")
        if (kind, row["id"]) in seen:
            raise ValueError("Duplicate request ID or acknowledgment")
        seen.add((kind, row["id"]))
        if kind == "issued" and not row["request"]:
            raise ValueError("Missing request name")

    issues = [(instant, row) for instant, row in commands
              if instant >= transition_at and row["kind"] == "issued"
              and row["source"] == record["remote_source"]]
    command_at, first = issues[0] if issues else (right, None)
    # A gap touching the transition from the left matters only if it extends past it.
    possible_earlier = any(end > transition_at and start < command_at for start, end in gaps)
    tied = first is not None and sum(instant == command_at for instant, _ in issues) > 1
    if possible_earlier:
        state, reason = "indeterminate", "missing_command_coverage"
    elif tied:
        state, reason = "indeterminate", "ambiguous_timestamp_order"
    elif first is None:
        state, reason = "none_recorded", "covered_interval_without_remote_issue"
    else:
        state, reason = "supported", "covered_from_handoff_to_first_issue"

    observed = None
    if first is not None and not tied:
        matching = [row for instant, row in commands
                    if instant >= command_at and row["kind"] == "receipt_ack"
                    and row["id"] == first["id"] and row["source"] == record["receiver"]]
        observed = {"at": first["at"], "id": first["id"], "request": first["request"],
                    "source": first["source"], "receipt_ack_at": matching[0]["at"] if matching else None}
    return {"case": record["case"], "synthetic": True,
            "handoff": {"state": "supported", "at": transition["at"],
                        "from": transition["from"], "to": transition["to"]},
            "first_remote_issue": {"state": state, "reason": reason,
                                   "command": observed if state == "supported" else None},
            "earliest_visible_remote_issue": observed,
            "command_gap_count": len(gaps),
            "unsupported_claims": ["operator_person_identity", "physical_execution", "incident_causation"]}


def read_report(path):
    raw = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), **summarize(json.loads(raw))}


def presentation(row):
    handoff, first = row["handoff"], row["first_remote_issue"]
    lines = [row["case"].upper(),
             "  Mode transition: {} to {} at {}.".format(handoff["from"], handoff["to"], handoff["at"]),
             "  First remote-session request: {} ({}).".format(first["state"], first["reason"])]
    observation = row["earliest_visible_remote_issue"]
    if observation:
        lines.append("  Earliest visible request: {} {} at {}. Receiver acknowledgment: {}.".format(
            observation["id"], observation["request"], observation["at"], observation["receipt_ack_at"] or "unobserved"))
    lines.append("  Input SHA-256: " + row["sha256"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Synthetic JSON records")
    parser.add_argument("--json", action="store_true", help="Print results in JSON format")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "fixtures"
    files = args.files or [directory / "intact.json", directory / "gap.json"]
    try:
        rows = [read_report(path) for path in files]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, "Replay input error: {}\n".format(exc))
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("\n\n".join(presentation(row) for row in rows))
        print("\nScope: synthetic logs. Operator identity, physical execution and incident causation are unestablished.")


if __name__ == "__main__":
    main()
