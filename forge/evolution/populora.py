"""forge.evolution.populora - PopuLoRA population lifecycle over a frozen base.

Spec source: LAP170 unified absorb-map row szl-forge (5), verbatim:
"Keep base B frozen and evaluate a population of LoRA adapters. Replace
self-calibration with peer rung score F_j = median_(t != j)(U_t(A_j)) -
lambda*risk_j, where teachers use disjoint evaluation shards and risk is
held-out conformal risk. Select, mutate, and cross over only scored
adapters; chain every evaluation to base/data/code/calibration digests;
base merge remains a separate owner-gated run."

Software note (absorb map): "use TRL/PEFT as execution plugins and emit
separate adapter, merged, and GGUF descendants with one offline
verifier." This module is the lifecycle + lineage layer only: it never
imports TRL/PEFT (pure stdlib), never starts training, and exposes a
TrainingPlugin seam that an owner wires to the real TRL/PEFT executor.
Without a plugin, training is UNAVAILABLE (fail-closed), never faked.

Doctrine: fail-closed. Malformed input raises ValueError with machine
reason codes; nothing is silently repaired. The base is FROZEN: every
adapter must bind to the one population base digest, and base merging is
refused in code (merge_base always raises) because it is a separate
owner-gated run. Pure stdlib, zero network, deterministic for a given
seed. Interop: the sibling szl.forge.lineage/v1 registry (lineage/)
stays untouched; this ledger is self-contained and its heads can be
seeded into that registry owner-gated.

Lap note: drafted lap180x v1; adversarial kimi audit (nonce
SZL-LAP180X-KIMI-AUDIT-9V3QK8, model kimi-k3.1-pro:cloud) returned RED
with 8 findings. v2 fixes the ones adjudicated real: record_score now
verifies the RungScore offline and binds it to the registered
adapter's digests (F3); verify_rung recomputes the score from the
record and checks every field (F6); mutate/crossover children enforce
the frozen-base and generation invariants (F7); the ledger verifier
replays event semantics, not just hashes (F4); and the training-seam
docstring states attestation limits honestly (F2). Findings F1 (head
must be anchored out-of-band; a fully reconstructed chain equals a new
chain by construction), F5 (shard disjointness is identity-level here;
item-set disjointness is the data pipeline's contract), and F8
(adapter/merged/GGUF descendant emission is owner-gated future work
outside this lifecycle+lineage lap) were rejected by adjudication as
designed scope; see the PR and wave-log receipt for the full
adjudication.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from forge.evaluation.peer_panel import RungScore, verify_rung

__all__ = [
    "AdapterParams",
    "Adapter",
    "PopulationLedger",
    "Population",
    "NullTrainingPlugin",
    "merge_base",
    "canonical_json",
]

_HEX64 = frozenset("0123456789abcdef")


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, tight separators, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _require_hex64(value: Any, name: str) -> str:
    """Fail-closed sha256 hex digest check: exactly 64 lowercase hex chars."""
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


def merge_base(*args: Any, **kwargs: Any) -> Any:
    """Base merge is a separate owner-gated run; this module refuses it."""
    raise ValueError(
        "BASE_MERGE_OWNER_GATED: merging deltas into the frozen base is a "
        "separate owner-gated run; forge.evolution.populora never merges"
    )


@dataclass(frozen=True)
class AdapterParams:
    """Deterministic mutation knobs for one adapter (TRL/PEFT consume these)."""

    lora_rank: int
    lora_alpha: float
    dropout: float
    seed: int

    def __post_init__(self) -> None:
        if isinstance(self.lora_rank, bool) or not isinstance(self.lora_rank, int) or not 1 <= self.lora_rank <= 64:
            raise ValueError(f"lora_rank must be int in [1, 64], got {self.lora_rank!r}")
        if _finite(self.lora_alpha, "lora_alpha") <= 0.0:
            raise ValueError(f"lora_alpha must be > 0, got {self.lora_alpha!r}")
        d = _finite(self.dropout, "dropout")
        if not 0.0 <= d <= 0.9:
            raise ValueError(f"dropout must be in [0.0, 0.9], got {self.dropout!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be int >= 0, got {self.seed!r}")

    def receipt_dict(self) -> Dict[str, Any]:
        return {
            "lora_rank": self.lora_rank,
            "lora_alpha": float(self.lora_alpha),
            "dropout": float(self.dropout),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class Adapter:
    """One population member. Binds to the frozen base and the evidence digests.

    parent_ids is () for genesis adapters, (parent,) for mutations, and
    (parent_a, parent_b) for crossovers. generation is 0 for genesis and
    max(parent generations) + 1 otherwise.
    """

    adapter_id: str
    own_teacher_id: str
    base_digest: str
    data_digest: str
    code_digest: str
    calibration_digest: str
    params: AdapterParams
    generation: int
    parent_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        _nonempty_str(self.adapter_id, "adapter_id")
        _nonempty_str(self.own_teacher_id, "own_teacher_id")
        _require_hex64(self.base_digest, "base_digest")
        _require_hex64(self.data_digest, "data_digest")
        _require_hex64(self.code_digest, "code_digest")
        _require_hex64(self.calibration_digest, "calibration_digest")
        if not isinstance(self.params, AdapterParams):
            raise ValueError("params must be an AdapterParams instance")
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError(f"generation must be int >= 0, got {self.generation!r}")
        if not isinstance(self.parent_ids, tuple):
            raise ValueError("parent_ids must be a tuple of strings")
        for pid in self.parent_ids:
            _nonempty_str(pid, "parent_id")
        if len(self.parent_ids) > 2:
            raise ValueError("parent_ids must have at most 2 entries")
        if self.parent_ids and len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("parent_ids must be distinct")
        if len(self.parent_ids) == 1 and self.generation != 1:
            # generation is validated against the ledger at registration;
            # a local sanity floor keeps malformed records out early.
            if self.generation < 1:
                raise ValueError("non-genesis adapters must have generation >= 1")

    def receipt_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "own_teacher_id": self.own_teacher_id,
            "base_digest": self.base_digest,
            "data_digest": self.data_digest,
            "code_digest": self.code_digest,
            "calibration_digest": self.calibration_digest,
            "params": self.params.receipt_dict(),
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
        }


def _valid_adapter_receipt(a: Any) -> bool:
    """Structural check of an adapter receipt dict during ledger replay."""
    try:
        if not isinstance(a, dict):
            return False
        for k in ("adapter_id", "own_teacher_id"):
            if not isinstance(a[k], str) or not a[k]:
                return False
        for k in ("base_digest", "data_digest", "code_digest", "calibration_digest"):
            _require_hex64(a[k], k)
        g = a["generation"]
        if isinstance(g, bool) or not isinstance(g, int) or g < 0:
            return False
        pids = a["parent_ids"]
        if not isinstance(pids, list) or len(pids) > 2:
            return False
        for pid in pids:
            if not isinstance(pid, str) or not pid:
                return False
        if len(set(pids)) != len(pids):
            return False
        if not isinstance(a["params"], dict):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


class PopulationLedger:
    """Hash-chained lifecycle ledger: every event extends the chain.

    Events: REGISTERED, SCORED, SELECTED, MUTATED, CROSSED, TRAINED.
    verify() recomputes every link offline AND replays event semantics
    (registration, scored-before-selected, selected-before-reproduction,
    scored-before-trained, frozen base, generation derivation), so a
    forged-but-well-formed event sequence does not verify. Tampering,
    reordering, and truncation of a persisted (events, head) pair are
    detected relative to the recorded head. SCOPE: the head must be
    anchored out-of-band (estate receipts); a fully reconstructed chain
    is indistinguishable from a newly created one by construction.
    Genesis binds the frozen base digest.
    """

    def __init__(self, base_digest: str) -> None:
        _require_hex64(base_digest, "base_digest")
        self._base_digest = base_digest
        self._head = _sha(canonical_json({"base_digest": base_digest, "seq": 0}))
        self._events: List[Dict[str, Any]] = [{"kind": "GENESIS", "seq": 0}]

    @property
    def base_digest(self) -> str:
        return self._base_digest

    @property
    def head(self) -> str:
        return self._head

    def _append(self, kind: str, record: Dict[str, Any]) -> None:
        seq = len(self._events)
        payload = dict(record)
        payload["seq"] = seq
        payload["kind"] = kind
        self._head = _sha(self._head + canonical_json(payload))
        self._events.append(payload)

    def extend(self, kind: str, record: Dict[str, Any]) -> str:
        """Append one event; returns the new head. Kind must be known."""
        if kind not in ("REGISTERED", "SCORED", "SELECTED", "MUTATED", "CROSSED", "TRAINED"):
            raise ValueError(f"unknown ledger event kind {kind!r}")
        if not isinstance(record, dict):
            raise ValueError("record must be a dict")
        self._append(kind, record)
        return self._head

    def events(self) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events]

    def verify(self) -> bool:
        """Offline recompute of every link + semantic replay. Fail-closed."""
        try:
            head = _sha(canonical_json({"base_digest": self._base_digest, "seq": 0}))
            registered: Dict[str, int] = {}
            scored: set = set()
            selected: set = set()
            for i, ev in enumerate(self._events[1:], start=1):
                if not isinstance(ev, dict) or ev.get("seq") != i:
                    return False
                payload = dict(ev)
                seq = payload.pop("seq", None)
                kind = payload.pop("kind", None)
                if seq != i or kind is None:
                    return False
                if not self._replay_event_ok(kind, payload, registered, scored, selected):
                    return False
                payload["seq"] = i
                payload["kind"] = kind
                head = _sha(head + canonical_json(payload))
            return head == self._head
        except (ValueError, TypeError):
            return False

    def _replay_event_ok(
        self,
        kind: str,
        payload: Dict[str, Any],
        registered: Dict[str, int],
        scored: set,
        selected: set,
    ) -> bool:
        """Semantic replay of one event against replay state. Fail-closed.

        Mirrors the Population runtime gates so a ledger written through
        the public extend() with forged-but-well-formed events does not
        verify offline.
        """
        try:
            if kind == "REGISTERED":
                a = payload.get("adapter")
                if not _valid_adapter_receipt(a):
                    return False
                aid = a["adapter_id"]
                if aid in registered:
                    return False
                if a["base_digest"] != self._base_digest:
                    return False
                parent_gen = 0
                for pid in a["parent_ids"]:
                    if pid not in registered:
                        return False
                    parent_gen = max(parent_gen, registered[pid])
                expected_gen = parent_gen + 1 if a["parent_ids"] else 0
                if a["generation"] != expected_gen:
                    return False
                registered[aid] = a["generation"]
                return True
            if kind == "SCORED":
                aid = payload.get("adapter_id")
                if not isinstance(aid, str) or aid not in registered:
                    return False
                _require_hex64(payload.get("rung_head"), "rung_head")
                sc = payload.get("score")
                if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not math.isfinite(sc):
                    return False
                scored.add(aid)
                return True
            if kind == "SELECTED":
                aid = payload.get("adapter_id")
                if not isinstance(aid, str) or aid not in scored:
                    return False
                selected.add(aid)
                return True
            if kind in ("MUTATED", "CROSSED"):
                a = payload.get("adapter")
                if not _valid_adapter_receipt(a):
                    return False
                aid = a["adapter_id"]
                if aid in registered:
                    return False
                if a["base_digest"] != self._base_digest:
                    return False
                pids = a["parent_ids"]
                if kind == "MUTATED" and len(pids) != 1:
                    return False
                if kind == "CROSSED" and len(pids) != 2:
                    return False
                parent_gen = 0
                for pid in pids:
                    if pid not in registered or pid not in selected:
                        return False
                    parent_gen = max(parent_gen, registered[pid])
                if a["generation"] != parent_gen + 1:
                    return False
                registered[aid] = a["generation"]
                return True
            if kind == "TRAINED":
                aid = payload.get("adapter_id")
                if not isinstance(aid, str) or aid not in scored:
                    return False
                _require_hex64(payload.get("artifact_digest"), "artifact_digest")
                return True
            return False
        except (KeyError, TypeError, ValueError):
            return False


class NullTrainingPlugin:
    """Fail-closed placeholder: no owner-wired TRL/PEFT executor, no training."""

    def train(self, adapter: Adapter) -> str:
        raise ValueError(
            "TRAINING_PLUGIN_UNAVAILABLE: training requires an owner-wired "
            "TRL/PEFT execution plugin; the null plugin never fakes a run"
        )


class Population:
    """A population of adapters over ONE frozen base, with lineage enforcement.

    Invariants enforced at every step:
    - B frozen: every adapter binds to the population base digest.
    - Scored-only selection: SELECTED requires a prior SCORED event.
    - Scored/selected-only reproduction: MUTATED and CROSSED parents must
      be SELECTED (and therefore scored). Self-scores never enter here;
      scoring itself lives in forge.evaluation.peer_panel.
    """

    def __init__(self, base_digest: str) -> None:
        self._ledger = PopulationLedger(base_digest)
        self._adapters: Dict[str, Adapter] = {}
        self._scored: Dict[str, str] = {}
        self._selected: set = set()

    @property
    def base_digest(self) -> str:
        return self._ledger.base_digest

    @property
    def head(self) -> str:
        return self._ledger.head

    def verify(self) -> bool:
        return self._ledger.verify()

    def events(self) -> List[Dict[str, Any]]:
        return self._ledger.events()

    def register(self, adapter: Adapter) -> str:
        """Register a new adapter. Genesis or any parent count; the base
        must match the population base (B frozen), ids must be unique, and
        generation must be exactly max(parent generations) + 1."""
        if not isinstance(adapter, Adapter):
            raise ValueError("register requires an Adapter instance")
        if adapter.base_digest != self._ledger.base_digest:
            raise ValueError(
                f"BASE_FROZEN_VIOLATION: adapter base {adapter.base_digest!r} "
                f"!= population base {self._ledger.base_digest!r}"
            )
        if adapter.adapter_id in self._adapters:
            raise ValueError(f"adapter_id already registered: {adapter.adapter_id!r}")
        parent_gen = 0
        for pid in adapter.parent_ids:
            if pid not in self._adapters:
                raise ValueError(f"parent not registered: {pid!r}")
            parent_gen = max(parent_gen, self._adapters[pid].generation)
        expected_gen = parent_gen + 1 if adapter.parent_ids else 0
        if adapter.generation != expected_gen:
            raise ValueError(
                f"generation must be {expected_gen} for parent_ids="
                f"{list(adapter.parent_ids)}, got {adapter.generation!r}"
            )
        self._adapters[adapter.adapter_id] = adapter
        return self._ledger.extend("REGISTERED", {"adapter": adapter.receipt_dict()})

    def record_score(self, adapter_id: str, rung: RungScore) -> str:
        """Record a VERIFIED peer rung score (RungScore from peer_panel).

        Fail-closed (kimi F3 fix): the rung must verify offline
        (verify_rung recomputes the score from its record), bind to this
        adapter's id, and bind to this adapter's base/data/code/
        calibration digests, so a fabricated score cannot unlock
        selection. The adapter must also bind to the population base
        (B frozen).
        """
        _nonempty_str(adapter_id, "adapter_id")
        if adapter_id not in self._adapters:
            raise ValueError(f"adapter not registered: {adapter_id!r}")
        if not isinstance(rung, RungScore):
            raise ValueError("record_score requires a RungScore produced by forge.evaluation.peer_panel")
        if not verify_rung(rung):
            raise ValueError(f"RUNG_VERIFY_FAILED: rung for {adapter_id!r} does not verify offline")
        a = self._adapters[adapter_id]
        rec = rung.record
        if rec["adapter_id"] != adapter_id:
            raise ValueError(
                f"RUNG_ADAPTER_MISMATCH: rung is bound to {rec['adapter_id']!r}, not {adapter_id!r}"
            )
        for field in ("base_digest", "data_digest", "code_digest", "calibration_digest"):
            if rec[field] != getattr(a, field):
                raise ValueError(
                    f"RUNG_DIGEST_MISMATCH: rung {field} does not match registered adapter {adapter_id!r}"
                )
        if a.base_digest != self._ledger.base_digest:
            raise ValueError("BASE_FROZEN_VIOLATION: scored adapter binds another base")
        self._scored[adapter_id] = rung.head
        return self._ledger.extend(
            "SCORED", {"adapter_id": adapter_id, "rung_head": rung.head, "score": rung.rung_score}
        )

    def select(self, adapter_id: str) -> str:
        """Select a scored adapter as a reproduction parent."""
        _nonempty_str(adapter_id, "adapter_id")
        if adapter_id not in self._adapters:
            raise ValueError(f"adapter not registered: {adapter_id!r}")
        if adapter_id not in self._scored:
            raise ValueError(f"SELECTION_REQUIRES_SCORE: adapter has no peer score: {adapter_id!r}")
        self._selected.add(adapter_id)
        return self._ledger.extend("SELECTED", {"adapter_id": adapter_id})

    def _require_selected(self, adapter_id: str) -> None:
        if adapter_id not in self._adapters:
            raise ValueError(f"adapter not registered: {adapter_id!r}")
        if adapter_id not in self._selected:
            raise ValueError(f"REPRODUCTION_REQUIRES_SELECTED_PARENT: {adapter_id!r}")

    def mutate(self, parent_id: str, child: Adapter) -> str:
        """Derive a mutation child from one SELECTED parent.

        Fail-closed (kimi F7 fix): evolved children enforce the same
        invariants as register() — frozen base and exact generation.
        """
        self._require_selected(parent_id)
        if not isinstance(child, Adapter):
            raise ValueError("mutate requires an Adapter child")
        if child.parent_ids != (parent_id,):
            raise ValueError(
                f"mutation child parent_ids must be ['{parent_id}'], got {list(child.parent_ids)}"
            )
        if child.base_digest != self._ledger.base_digest:
            raise ValueError(
                f"BASE_FROZEN_VIOLATION: child base {child.base_digest!r} "
                f"!= population base {self._ledger.base_digest!r}"
            )
        expected_gen = self._adapters[parent_id].generation + 1
        if child.generation != expected_gen:
            raise ValueError(
                f"mutation child generation must be {expected_gen}, got {child.generation!r}"
            )
        if child.adapter_id in self._adapters:
            raise ValueError(f"adapter_id already registered: {child.adapter_id!r}")
        self._adapters[child.adapter_id] = child
        return self._ledger.extend("MUTATED", {"adapter": child.receipt_dict()})

    def crossover(self, parent_a: str, parent_b: str, child: Adapter) -> str:
        """Derive a crossover child from two SELECTED parents.

        Fail-closed (kimi F7 fix): evolved children enforce the same
        invariants as register() — frozen base and exact generation.
        """
        self._require_selected(parent_a)
        self._require_selected(parent_b)
        if parent_a == parent_b:
            raise ValueError("crossover parents must be distinct")
        if not isinstance(child, Adapter):
            raise ValueError("crossover requires an Adapter child")
        expected = tuple(sorted((parent_a, parent_b)))
        if child.parent_ids != expected:
            raise ValueError(
                f"crossover child parent_ids must be {list(expected)}, got {list(child.parent_ids)}"
            )
        if child.base_digest != self._ledger.base_digest:
            raise ValueError(
                f"BASE_FROZEN_VIOLATION: child base {child.base_digest!r} "
                f"!= population base {self._ledger.base_digest!r}"
            )
        expected_gen = max(
            self._adapters[parent_a].generation, self._adapters[parent_b].generation
        ) + 1
        if child.generation != expected_gen:
            raise ValueError(
                f"crossover child generation must be {expected_gen}, got {child.generation!r}"
            )
        if child.adapter_id in self._adapters:
            raise ValueError(f"adapter_id already registered: {child.adapter_id!r}")
        self._adapters[child.adapter_id] = child
        return self._ledger.extend("CROSSED", {"adapter": child.receipt_dict()})

    def execute_training(self, plugin: Any, adapter_id: str) -> str:
        """Run the owner-wired training plugin for one adapter.

        The plugin contract: train(adapter) -> artifact sha256 hex digest.
        HONEST LIMITS (kimi F2 fix): this is an ATTESTATION seam, not
        proof of work. A failed plugin (one that raises) leaves no
        TRAINED event, but a LYING plugin is NOT detectable here — code
        cannot verify that real training happened, and the TRAINED
        receipt only records the plugin's claimed artifact digest. The
        owner must independently verify the artifact before any
        owner-gated merge. The null plugin refuses (training
        unavailable), so nothing trains unless the owner wired TRL/PEFT.
        """
        if not callable(getattr(plugin, "train", None)):
            raise ValueError("TRAINING_PLUGIN_INVALID: plugin must expose train(adapter)")
        if adapter_id not in self._adapters:
            raise ValueError(f"adapter not registered: {adapter_id!r}")
        if adapter_id not in self._scored:
            raise ValueError(f"TRAINING_REQUIRES_SCORE: adapter has no peer score: {adapter_id!r}")
        artifact = plugin.train(self._adapters[adapter_id])
        _require_hex64(artifact, "artifact digest from plugin")
        return self._ledger.extend(
            "TRAINED", {"adapter_id": adapter_id, "artifact_digest": artifact}
        )
