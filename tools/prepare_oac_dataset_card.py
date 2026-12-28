# SPDX-License-Identifier: Apache-2.0
"""Produce a review copy of the pinned dataset card on stdout. No Hub access.

Run from Forge with python -m tools.prepare_oac_dataset_card. This does
not modify the byte-exact staging tree or change the writer's allowed paths.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from tools.publish_oac_hub import PROFILES, validate_card


PRIOR_SHA256 = "2e1de5e9a1f3160053c6a772d3233339825f2c8fb323b371fa40d4b9fb9915c8"
REPAIRED_SHA256 = "ede54ce992512f598fd6501d7341325b61b808db651b3dee816dd163553d6cf4"


def prepare(raw: bytes) -> bytes:
    digest = hashlib.sha256(raw).hexdigest()
    if digest == REPAIRED_SHA256:
        validate_card(raw, allow_crlf=True)
        return raw
    if digest != PRIOR_SHA256:
        raise ValueError("dataset card has changed since inspection")
    header = b"---\ntags:\n  - szl-kind:evidence\n---\n\n"
    if not raw.startswith(header + b"---\r\nlicense:"):
        raise ValueError("unexpected dataset card header")
    candidate = raw[len(header):].replace(
        b"\ntags:\r\n", b"\ntags:\r\n  - szl-kind:evidence\r\n", 1
    )
    validate_card(candidate, allow_crlf=True)
    if hashlib.sha256(candidate).hexdigest() != REPAIRED_SHA256:
        raise ValueError("unexpected candidate bytes")
    return candidate


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    card = root / PROFILES["oac-v1-dataset"].staged_dir / "README.md"
    sys.stdout.buffer.write(prepare(card.read_bytes()))
