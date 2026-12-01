"""Synthetic read-only command journals. Partition base scenarios before making variants."""

from __future__ import annotations

import hashlib
import random
from datetime import datetime, timedelta, timezone

SEED = 12972611
SPLIT_SIZES = {"train": 576, "validation": 144, "test": 240}
VARIANTS = 8
REQUESTS = ("REQUEST_STATUS", "QUERY_HEALTH", "READ_CLOCK", "GET_VERSION")


def split_ids():
    groups = list(range(sum(SPLIT_SIZES.values())))
    random.Random(SEED).shuffle(groups)
    result = {}
    offset = 0
    for name, size in SPLIT_SIZES.items():
        result[name] = groups[offset:offset + size]
        offset += size
    return result


def rng_for(group_id, namespace):
    seed = hashlib.sha256(f"handoff/v1/{SEED}/{group_id}/{namespace}".encode()).digest()
    return random.Random(seed)


def scenario(group_id):
    """Generate a latent log once. Gaps and event order are materialized separately."""
    rng = rng_for(group_id, "latent")
    left_ms = 0
    right_ms = rng.randint(3000, 12500)
    transition = rng.randint(500, right_ms - 1550)
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=group_id, milliseconds=rng.randrange(3600000)
    )
    remote = f"session-{rng.getrandbits(32):08x}"
    receiver = f"receiver-{rng.getrandbits(32):08x}"
    events = []

    def add(offset, index, source):
        request_id = f"query-{index}-{rng.getrandbits(24):06x}"
        events.append((offset, {"kind": "issued", "id": request_id, "source": source,
                                "request": rng.choice(REQUESTS)}))
        ack_at = offset + rng.randint(1, 60)
        if rng.random() < 0.76 and ack_at < right_ms:
            events.append((ack_at, {"kind": "receipt_ack", "id": request_id, "source": receiver}))

    add(rng.randrange(transition), -1, remote)
    first = transition + rng.randint(0, 440)
    count = 0 if rng.random() < 0.10 else rng.randint(1, 5)
    for index in range(count):
        current = first if index == 0 else rng.randrange(first + 10, right_ms)
        add(current, index, remote)
    if count and rng.random() < 0.18:
        add(first, count, remote)
    for index in range(rng.randint(0, 3)):
        add(rng.randrange(transition, right_ms), 100 + index, "other-" + remote)
    return origin, left_ms, right_ms, transition, first, remote, receiver, events


def gap_windows(variant, rng, end, handoff, first):
    if variant == 0:
        return []
    if variant == 1:  # pre-handoff, exactly adjacent on some examples
        return [(max(0, handoff - rng.randint(1, 300)), handoff)]
    if variant == 2:
        return [(max(0, handoff - rng.randint(0, 100)), handoff + rng.randint(1, 150))]
    if variant == 3:
        return [(first, min(end, first + rng.randint(1, 250)))]
    if variant == 4:
        start = min(end - 1, first + rng.randint(1, 300))
        return [(start, min(end, start + rng.randint(1, 250)))]
    if variant == 5:
        start = rng.randint(handoff, first)
        return [(start, min(end, start + rng.choice((1, 2, 4, 20, 80))))]
    if variant == 6:
        return [(handoff, end)]
    gaps = []
    for _ in range(rng.randint(1, 4)):
        start = rng.randrange(end)
        gaps.append((start, min(end, start + rng.randint(1, 1100))))
    return gaps


def records(group_id):
    origin, left, end, handoff, first, remote, receiver, latent = scenario(group_id)

    def stamp(ms):
        return (origin + timedelta(milliseconds=ms)).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    for variant in range(VARIANTS):
        rng = rng_for(group_id, f"variant-{variant}")
        gaps = gap_windows(variant, rng, end, handoff, first)
        events = [{"at": stamp(t), **row} for t, row in latent
                  if not any(lo <= t < hi for lo, hi in gaps)]
        rng.shuffle(events)
        yield {
            "format": "szl.synthetic-handoff.v1", "case": f"synthetic-{group_id}-{variant}",
            "synthetic": True, "clock": "Shared synthetic UTC clock at millisecond resolution.",
            "window": {"start": stamp(left), "end": stamp(end)},
            "control": {"capture": "event-driven", "gaps": [], "events": [
                {"kind": "state", "at": stamp(left), "mode": "autonomous"},
                {"kind": "transition", "at": stamp(handoff), "from": "autonomous", "to": "remote"}
            ]},
            "command_audit": {"capture": "event-driven", "events": events,
                              "gaps": [{"start": stamp(lo), "end": stamp(hi)} for lo, hi in gaps]},
            "remote_source": remote, "receiver": receiver,
        }
