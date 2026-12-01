# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Verbatim predicate extracted from szl_khipu/formulas.py; see source.json."""
from typing import Sequence


def seq_strictly_increasing(seq: Sequence[int]) -> bool:
    """F22 — sequence numbers strictly increase."""
    s = list(seq)
    return all(s[i] > s[i - 1] for i in range(1, len(s)))
