"""Evaluate a frozen handoff model on a second synthetic event-log generator.

The generator uses integer milliseconds. It does not call the training generator or
read either model predictions or replay results when assigning expected evidence.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import argparse
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
FAMILIES = ("single_stream", "two_sessions", "two_gaps", "timestamp_collisions")
N_PER_FAMILY = 96


def make_case(family, index):
    rng = Random(f"second-generator:v1/{family}/{index}")
    epoch = datetime(2032, 1, 1, tzinfo=timezone.utc) + timedelta(days=index)
    end = rng.randint(2500, 7500)
    switch = rng.randint(260, end // 2)
    source = f"console-{rng.randrange(10**6):06d}"
    receiver = f"listener-{rng.randrange(10**6):06d}"
    events = []
    count = 0 if index % 12 == 0 else rng.randint(1, 5)
    offsets = sorted(rng.sample(range(switch, end - 51), count))
    if family == "timestamp_collisions" and len(offsets) >= 2:
        offsets[1] = offsets[0]

    def stamp(tick):
        return (epoch + timedelta(milliseconds=tick)).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    for k, tick in enumerate(offsets):
        key = f"event-{k:03d}"
        events.append((tick, {"kind":"issued","id":key,"source":source,"request":"READ_STATUS"}))
        if rng.randrange(4):
            events.append((tick + rng.randint(0, 49), {"kind":"receipt_ack","id":key,"source":receiver}))
    if family == "two_sessions":
        for k in range(3):
            events.append((rng.randrange(end), {"kind":"issued","id":f"other-{k}",
                                               "source":"diagnostics","request":"QUERY_HEALTH"}))
    start = rng.randrange(0, end - 1)
    if offsets and index % 5 == 0:
        start = offsets[0]
    elif index % 5 == 1:
        start = switch
    gaps = [] if index % 4 == 0 else [(start, min(end, start + rng.randint(1, end // 3)))]
    if family == "two_gaps":
        start2 = rng.randrange(0, end - 1)
        gaps.append((start2, min(end, start2 + rng.randint(1, end // 5))))
    visible = [(t,e) for t,e in events if not any(a <= t < b for a,b in gaps)]
    rng.shuffle(visible)
    record = {
        "format":"szl.synthetic-handoff.v1","synthetic":True,"case":"scenario",
        "clock":"Shared synthetic UTC event clock with exact millisecond timestamps.",
        "window":{"start":stamp(0),"end":stamp(end)},"remote_source":source,"receiver":receiver,
        "control":{"capture":"event-driven","gaps":[],"events":[
            {"kind":"state","mode":"autonomous","at":stamp(0)},
            {"kind":"transition","from":"autonomous","to":"remote","at":stamp(switch)}]},
        "command_audit":{"capture":"event-driven","gaps":[{"start":stamp(a),"end":stamp(b)} for a,b in gaps],
                         "events":[{**e,"at":stamp(t)} for t,e in visible]}
    }
    times = sorted(t for t in offsets if all(not (a <= t < b) for a,b in gaps))
    # Unseen requests are possible in any missing post-transition audit interval.
    first = times[0] if times else end
    missing = any(max(switch,a) < min(first,b) for a,b in gaps)
    if missing or (len(times) >= 2 and times[0] == times[1]):
        state = "indeterminate"
    else:
        state = "supported" if times else "none_recorded"
    return record, state


def evaluate(model_path=None):
    from math_bridge import holdout_metrics
    from model import features, load_model, support_score
    from replay import summarize
    artifact, model_digest = load_model(model_path)
    probs, labels, rows = [], [], []
    totals = Counter()
    scenarios_hash = sha256()
    for family in FAMILIES:
        for idx in range(N_PER_FAMILY):
            record, expected = make_case(family, idx)
            encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            scenarios_hash.update(len(encoded).to_bytes(8, "big") + encoded)
            seen = summarize(record)["first_remote_issue"]["state"]
            if seen != expected:
                raise ValueError(f"{family}/{idx}: expected {expected}, replay returned {seen}")
            flipped = deepcopy(record)
            flipped["command_audit"]["events"].reverse()
            if summarize(flipped) != summarize(record):
                raise ValueError(f"Order changed replay result for {family}/{idx}")
            prob = support_score(features(record), artifact["intercept"], artifact["weights"])
            if not 0.0 <= prob <= 1.0:
                raise ValueError("Invalid advisory")
            label = int(expected == "supported")
            probs.append(prob)
            labels.append(label)
            totals[expected] += 1
            rows.append({"family":family,"scenario":idx,"sha256":sha256(encoded).hexdigest(),
                         "evidence_state":expected,"p_supported":round(prob,9)})
    agreements = sum((p >= .5) == bool(y) for p,y in zip(probs, labels))
    return {"scope":"Software-only second synthetic generator. The binary target is first-request support.",
            "families":list(FAMILIES),"cases_per_family":N_PER_FAMILY,"n":len(labels),
            "generated_input_sha256":scenarios_hash.hexdigest(),"model_file_sha256":model_digest,
            "generator_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "replay_matches_integer_time_oracle":len(rows),"replay_storage_order_invariants":len(rows),
            "state_counts":dict(totals),"advisory_agreement_at_0_5":agreements,
            "advisory_false_support_at_0_5":sum(p >= .5 and not y for p,y in zip(probs,labels)),
            "advisory_missed_support_at_0_5":sum(p < .5 and y for p,y in zip(probs,labels)),
            "metrics":holdout_metrics(probs, labels),"cases":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, help="Model artifact to qualify (defaults to the bundled model)")
    args = parser.parse_args()
    result = evaluate(args.model)
    if args.output:
        args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
    print(json.dumps({k:v for k,v in result.items() if k not in ("cases","metrics")}, indent=2))
