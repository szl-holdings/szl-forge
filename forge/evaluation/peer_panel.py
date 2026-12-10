"""forge.evaluation.peer_panel - peer rung scoring with excluded self-scores.

Spec source: LAP170 unified absorb-map row szl-forge (5), verbatim:
"Replace self-calibration with peer rung score F_j =
median_(t != j)(U_t(A_j)) - lambda*risk_j, where teachers use disjoint
evaluation shards and risk is held-out conformal risk."

Guarantees (all fail-closed, all test-pinned):
- Teachers occupy DISJOINT evaluation shards: duplicate shard ids are
  rejected at panel construction.
- Self-scores are EXCLUDED from the median: teacher t == the adapter's
  own teacher never contributes U_t(A_j); a panel with no non-self
  teacher is rejected; a MISSING non-self teacher utility is rejected
  (never silently skipped).
- risk is a validated held-out conformal risk in [0.0, 1.0]; lambda is
  a validated finite penalty >= 0.
- Every scored rung produces a hash-chained receipt bound to the
  adapter's base/data/code/calibration digests, verifiable offline via
  verify_rung(). The excluded self utility is included in the receipt
  record for honesty (marked excluded), so audits can see it was
  computed and dropped, not hidden.
- bootstrap_delta_ci gives a deterministic (seeded) bootstrap interval
  for the held-out mean delta between two adapter sets, per the absorb
  map's applicability test.

Doctrine: fail-closed, pure stdlib, zero network, deterministic.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

__all__ = [
    "Shard",
    "Teacher",
    "PeerPanel",
    "RungScore",
    "verify_rung",
    "bootstrap_delta_ci",
    "canonical_json",
]

_HEX64 = frozenset("0123456789abcdef")


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, tight separators, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _require_hex64(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in _HEX64 for c in value):
        raise ValueError(f"{name} must be a 64-char lowercase sha256 hex string, got {value!r}")
    return value


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


@dataclass(frozen=True)
class Shard:
    """One disjoint evaluation shard (identity + declared item count)."""

    shard_id: str
    item_count: int

    def __post_init__(self) -> None:
        _nonempty_str(self.shard_id, "shard_id")
        if isinstance(self.item_count, bool) or not isinstance(self.item_count, int) or self.item_count < 1:
            raise ValueError(f"item_count must be int >= 1, got {self.item_count!r}")


@dataclass(frozen=True)
class Teacher:
    """A scoring teacher bound to exactly one shard."""

    teacher_id: str
    shard: Shard

    def __post_init__(self) -> None:
        _nonempty_str(self.teacher_id, "teacher_id")
        if not isinstance(self.shard, Shard):
            raise ValueError("shard must be a Shard instance")


class PeerPanel:
    """A panel of teachers on disjoint shards; scores adapters without self-scores."""

    def __init__(self, teachers: Sequence[Teacher], lam: float, min_teachers: int = 2) -> None:
        if isinstance(lam, bool) or not isinstance(lam, (int, float)):
            raise ValueError(f"lam must be a real number, got {lam!r}")
        lam_f = _finite(lam, "lam")
        if lam_f < 0.0:
            raise ValueError(f"lam must be >= 0, got {lam!r}")
        if isinstance(min_teachers, bool) or not isinstance(min_teachers, int) or min_teachers < 2:
            raise ValueError(f"min_teachers must be int >= 2, got {min_teachers!r}")
        if not isinstance(teachers, (list, tuple)) or len(teachers) < min_teachers:
            raise ValueError(f"panel requires at least {min_teachers} teachers, got {len(teachers) if isinstance(teachers, (list, tuple)) else type(teachers).__name__}")
        seen_t: set = set()
        seen_s: set = set()
        for t in teachers:
            if not isinstance(t, Teacher):
                raise ValueError("panel teachers must be Teacher instances")
            if t.teacher_id in seen_t:
                raise ValueError(f"duplicate teacher_id: {t.teacher_id!r}")
            if t.shard.shard_id in seen_s:
                raise ValueError(f"NON_DISJOINT_SHARDS: shard id used twice: {t.shard.shard_id!r}")
            seen_t.add(t.teacher_id)
            seen_s.add(t.shard.shard_id)
        self._teachers: Tuple[Teacher, ...] = tuple(teachers)
        self._lam = lam_f

    @property
    def lam(self) -> float:
        return self._lam

    @property
    def teacher_ids(self) -> Tuple[str, ...]:
        return tuple(t.teacher_id for t in self._teachers)

    def peer_utility(self, own_teacher_id: str, utilities: Mapping[str, float]) -> float:
        """Median utility over every teacher EXCEPT the adapter's own.

        Fail-closed: own_teacher_id must be a panel member; every panel
        teacher must have a utility entry; every utility must be finite.
        """
        _nonempty_str(own_teacher_id, "own_teacher_id")
        if own_teacher_id not in {t.teacher_id for t in self._teachers}:
            raise ValueError(f"own_teacher_id is not a panel member: {own_teacher_id!r}")
        if not isinstance(utilities, dict):
            raise ValueError("utilities must be a dict teacher_id -> float")
        for t in self._teachers:
            if t.teacher_id not in utilities:
                raise ValueError(f"MISSING_UTILITY: teacher {t.teacher_id!r} has no utility entry")
        for tid, u in utilities.items():
            _nonempty_str(tid, "utility teacher_id")
            _finite(u, f"utility[{tid!r}]")
        non_self = [
            float(utilities[t.teacher_id]) for t in self._teachers if t.teacher_id != own_teacher_id
        ]
        if not non_self:
            raise ValueError(f"SELF_SCORE_ONLY: no non-self teachers remain for own teacher {own_teacher_id!r}")
        return statistics.median(non_self)

    def peer_score(
        self,
        adapter_id: str,
        own_teacher_id: str,
        base_digest: str,
        data_digest: str,
        code_digest: str,
        calibration_digest: str,
        utilities: Mapping[str, float],
        heldout_conformal_risk: float,
    ) -> "RungScore":
        """Full peer rung score F_j = median_(t != j)(U_t(A_j)) - lam * risk_j."""
        _nonempty_str(adapter_id, "adapter_id")
        _require_hex64(base_digest, "base_digest")
        _require_hex64(data_digest, "data_digest")
        _require_hex64(code_digest, "code_digest")
        _require_hex64(calibration_digest, "calibration_digest")
        risk = _finite(heldout_conformal_risk, "heldout_conformal_risk")
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"heldout_conformal_risk must be in [0.0, 1.0], got {heldout_conformal_risk!r}")
        utility_median = self.peer_utility(own_teacher_id, utilities)
        f = utility_median - self._lam * risk
        if not math.isfinite(f):
            raise ValueError(f"computed rung score is not finite: {f!r}")
        excluded_utility = float(utilities[own_teacher_id])
        record = {
            "schema": "szl.forge.peer-rung/v1",
            "adapter_id": adapter_id,
            "own_teacher_id": own_teacher_id,
            "base_digest": base_digest,
            "data_digest": data_digest,
            "code_digest": code_digest,
            "calibration_digest": calibration_digest,
            "lam": self._lam,
            "heldout_conformal_risk": risk,
            "utility_median_nonself": utility_median,
            "utilities": {tid: float(u) for tid, u in sorted(utilities.items())},
            "excluded_teacher_utility": {"teacher_id": own_teacher_id, "utility": excluded_utility, "excluded": True},
            "rung_score": f,
        }
        head = _sha(canonical_json(record))
        return RungScore(
            adapter_id=adapter_id,
            rung_score=f,
            utility_median=utility_median,
            heldout_conformal_risk=risk,
            lam=self._lam,
            head=head,
            record=record,
        )


@dataclass(frozen=True)
class RungScore:
    """One scored rung with its hash-bound receipt record."""

    adapter_id: str
    rung_score: float
    utility_median: float
    heldout_conformal_risk: float
    lam: float
    head: str
    record: Dict[str, Any]

    def __post_init__(self) -> None:
        _nonempty_str(self.adapter_id, "adapter_id")
        _require_hex64(self.head, "head")
        if not isinstance(self.record, dict):
            raise ValueError("record must be a dict")


def verify_rung(rung: RungScore) -> bool:
    """Offline recompute of the rung score AND head from its record.

    Fail-closed (kimi F6 fix): recomputes the non-self median and
    F = median - lam * risk directly from the record's utilities, then
    checks every RungScore field against the record, and only then
    accepts the head binding — so a receipt whose fields, record values,
    or recomputed score disagree does not verify, even if its head was
    recomputed over a doctored record. SCOPE: a standalone rung can
    always be fully re-created (fresh record, fresh head); catching
    re-signed scores is the population ledger's job — SCORED events bind
    rung heads into the anchored lifecycle chain.
    """
    try:
        if not isinstance(rung, RungScore):
            return False
        rec = rung.record
        own = rec["own_teacher_id"]
        utilities = rec["utilities"]
        if not isinstance(utilities, dict) or own not in utilities:
            return False
        non_self = [float(u) for t, u in utilities.items() if t != own]
        if not non_self:
            return False
        med = statistics.median(non_self)
        lam = float(rec["lam"])
        risk = float(rec["heldout_conformal_risk"])
        f = med - lam * risk
        if not math.isfinite(f):
            return False
        if (
            rung.adapter_id != rec["adapter_id"]
            or rung.rung_score != f
            or rung.utility_median != med
            or rung.lam != lam
            or rung.heldout_conformal_risk != risk
            or rec["utility_median_nonself"] != med
            or rec["rung_score"] != f
        ):
            return False
        return _sha(canonical_json(rec)) == rung.head
    except (KeyError, TypeError, ValueError):
        return False


def bootstrap_delta_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    seed: int,
    replicates: int = 2000,
) -> Tuple[float, float, float]:
    """Deterministic bootstrap CI for delta = mean(A) - mean(B).

    Returns (observed_delta, ci_low, ci_high) at the central 95%.
    Fail-closed on empty sequences, non-finite values, bad seed, or
    replicates < 100. Deterministic for a given seed.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be int >= 0, got {seed!r}")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 100:
        raise ValueError(f"replicates must be int >= 100, got {replicates!r}")
    a = [_finite(v, "scores_a element") for v in scores_a]
    b = [_finite(v, "scores_b element") for v in scores_b]
    if not a or not b:
        raise ValueError("both score sequences must be non-empty")
    observed = statistics.fmean(a) - statistics.fmean(b)
    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(replicates):
        sa = [a[rng.randrange(len(a))] for _ in range(len(a))]
        sb = [b[rng.randrange(len(b))] for _ in range(len(b))]
        deltas.append(statistics.fmean(sa) - statistics.fmean(sb))
    deltas.sort()
    lo = deltas[int(math.floor(0.025 * (replicates - 1)))]
    hi = deltas[int(math.ceil(0.975 * (replicates - 1)))]
    return observed, lo, hi
