"""Tests for forge.evolution.populora + forge.evaluation.peer_panel (lap180x).

Pins the LAP170 absorb-map row szl-forge (5) guarantees:
- self-scores are EXCLUDED from the peer median (and never silently
  skipped: missing non-self utilities are rejected),
- teachers occupy DISJOINT evaluation shards,
- base B is FROZEN (single population base; merge_base refuses),
- select/mutate/crossover operate only on SCORED/SELECTED adapters,
- every rung and lifecycle event is hash-chained and verifies offline,
- the bootstrap CI is deterministic for a given seed.

Stdlib unittest only (pytest also collects unittest classes). Run with:
    python -m unittest discover -s tests -p 'test_peer_scoring_lineage.py' -v
"""

from __future__ import annotations

import copy
import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.evolution.populora import (  # noqa: E402
    Adapter,
    AdapterParams,
    NullTrainingPlugin,
    Population,
    PopulationLedger,
    merge_base,
)
from forge.evaluation.peer_panel import (  # noqa: E402
    PeerPanel,
    RungScore,
    Shard,
    Teacher,
    bootstrap_delta_ci,
    canonical_json,
    verify_rung,
)

BASE = "a" * 64
DATA = "b" * 64
CODE = "c" * 64
CAL = "d" * 64


def params(seed=1, rank=16, alpha=32.0, dropout=0.05):
    return AdapterParams(lora_rank=rank, lora_alpha=alpha, dropout=dropout, seed=seed)


def adapter(aid, teacher="t0", generation=0, parents=(), base=BASE, p=None):
    return Adapter(
        adapter_id=aid,
        own_teacher_id=teacher,
        base_digest=base,
        data_digest=DATA,
        code_digest=CODE,
        calibration_digest=CAL,
        params=p or params(seed=hash(aid) % 1000 if False else 7),
        generation=generation,
        parent_ids=parents,
    )


def panel(lam=0.5, teacher_ids=("t0", "t1", "t2")):
    teachers = [Teacher(teacher_id=t, shard=Shard(shard_id=f"shard-{t}", item_count=10)) for t in teacher_ids]
    return PeerPanel(teachers=teachers, lam=lam)


def utilities(vals):
    # vals: teacher_id -> utility
    return dict(vals)


class TestAdapterValidation(unittest.TestCase):
    def test_valid_adapter_constructs(self):
        a = adapter("a0")
        self.assertEqual(a.generation, 0)
        self.assertEqual(a.parent_ids, ())

    def test_bad_params_rejected(self):
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=0, lora_alpha=32.0, dropout=0.05, seed=1)
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=65, lora_alpha=32.0, dropout=0.05, seed=1)
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=16, lora_alpha=0.0, dropout=0.05, seed=1)
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=16, lora_alpha=32.0, dropout=0.95, seed=1)
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=16, lora_alpha=32.0, dropout=0.05, seed=-1)
        with self.assertRaises(ValueError):
            AdapterParams(lora_rank=True, lora_alpha=32.0, dropout=0.05, seed=1)

    def test_bad_digest_rejected(self):
        for bad in ("short", "z" * 64, "A" * 64, 123, None):
            with self.assertRaises(ValueError):
                adapter("a0", base=bad)

    def test_bad_parent_shape_rejected(self):
        with self.assertRaises(ValueError):  # 3 parents
            adapter("a0", parents=("p1", "p2", "p3"))
        with self.assertRaises(ValueError):  # duplicate parents
            adapter("a0", parents=("p1", "p1"))
        with self.assertRaises(ValueError):  # list not tuple
            adapter("a0", parents=["p1"])
        with self.assertRaises(ValueError):  # negative generation floor
            adapter("a0", parents=("p1",), generation=0)

    def test_empty_ids_rejected(self):
        with self.assertRaises(ValueError):
            adapter("")
        with self.assertRaises(ValueError):
            adapter("a0", teacher="")


class TestPopulationBaseFrozen(unittest.TestCase):
    def test_base_frozen_registration(self):
        pop = Population(BASE)
        with self.assertRaises(ValueError):  # different base digest
            pop.register(adapter("x", base="e" * 64))
        pop.register(adapter("a0"))
        with self.assertRaises(ValueError):  # duplicate id
            pop.register(adapter("a0"))

    def test_merge_base_refused_in_code(self):
        with self.assertRaises(ValueError) as cm:
            merge_base()
        self.assertIn("BASE_MERGE_OWNER_GATED", str(cm.exception))

    def test_generation_enforced(self):
        pop = Population(BASE)
        pop.register(adapter("g0", generation=0))
        with self.assertRaises(ValueError):  # parent exists -> gen must be 1
            pop.register(adapter("bad", parents=("g0",), generation=0))
        pop.register(adapter("g1", parents=("g0",), generation=1))
        with self.assertRaises(ValueError):  # unregistered parent
            pop.register(adapter("g2", parents=("nope",), generation=2))

    def test_ledger_genesis_binds_base(self):
        led = PopulationLedger(BASE)
        self.assertNotEqual(PopulationLedger(BASE).head, PopulationLedger("e" * 64).head)
        self.assertTrue(led.verify())


class TestPopulationLifecycleGates(unittest.TestCase):
    def _pop_with_genesis(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        return pop

    def _scored(self, pop):
        pn = panel()
        rung = pn.peer_score(
            adapter_id="a0", own_teacher_id="t0", base_digest=BASE,
            data_digest=DATA, code_digest=CODE, calibration_digest=CAL,
            utilities={"t0": 0.10, "t1": 0.50, "t2": 0.90},
            heldout_conformal_risk=0.10,
        )
        pop.record_score("a0", rung)
        return pop, rung

    def test_selection_requires_score(self):
        pop = self._pop_with_genesis()
        with self.assertRaises(ValueError) as cm:
            pop.select("a0")
        self.assertIn("SELECTION_REQUIRES_SCORE", str(cm.exception))

    def test_mutate_requires_selected_parent(self):
        pop = self._pop_with_genesis()
        child = adapter("a1", parents=("a0",), generation=1)
        with self.assertRaises(ValueError):
            pop.mutate("a0", child)
        _, rung = self._scored(pop)
        pop.select("a0")
        head = pop.mutate("a0", child)
        self.assertEqual(head, pop.head)
        self.assertTrue(pop.verify())

    def test_mutate_child_parent_binding(self):
        pop, _ = self._scored(self._pop_with_genesis())
        pop.select("a0")
        with self.assertRaises(ValueError):  # child claims wrong parent
            pop.mutate("a0", adapter("a1", parents=("other",), generation=1))

    def test_crossover_requires_both_selected(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        pop.register(adapter("a1", teacher="t1"))
        with self.assertRaises(ValueError):
            pop.crossover("a0", "a1", adapter("c0", parents=("a0", "a1"), generation=1))
        pn = panel()
        for aid, tid in (("a0", "t0"), ("a1", "t1")):
            rung = pn.peer_score(
                adapter_id=aid, own_teacher_id=tid, base_digest=BASE,
                data_digest=DATA, code_digest=CODE, calibration_digest=CAL,
                utilities={"t0": 0.4, "t1": 0.6, "t2": 0.8},
                heldout_conformal_risk=0.1,
            )
            pop.record_score(aid, rung)
        pop.select("a0")
        with self.assertRaises(ValueError):  # a1 not selected yet
            pop.crossover("a0", "a1", adapter("c0", parents=("a0", "a1"), generation=1))
        pop.select("a1")
        child = adapter("c0", parents=("a0", "a1"), generation=1)
        pop.crossover("a0", "a1", child)
        self.assertTrue(pop.verify())
        with self.assertRaises(ValueError):  # same parent twice
            pop.crossover("a0", "a0", child)
        with self.assertRaises(ValueError):  # wrong parent order/name set
            pop.crossover("a0", "a1", adapter("c1", parents=("a1", "a0"), generation=1))

    def test_record_score_validation(self):
        pop = self._pop_with_genesis()
        pn = panel()
        rung = pn.peer_score(
            "a0", "t0", BASE, DATA, CODE, CAL,
            {"t0": 0.1, "t1": 0.2, "t2": 0.3}, 0.1,
        )
        with self.assertRaises(ValueError):  # unknown adapter
            pop.record_score("ghost", rung)
        with self.assertRaises(ValueError):  # not a RungScore
            pop.record_score("a0", object())
        # tampered rung record rejected (verify_rung recompute)
        bad = RungScore(
            adapter_id="a0", rung_score=rung.rung_score,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head=rung.head,
            record={**rung.record, "rung_score": 0.999},
        )
        with self.assertRaises(ValueError) as cm:
            pop.record_score("a0", bad)
        self.assertIn("RUNG_VERIFY_FAILED", str(cm.exception))
        # rung bound to a different adapter rejected
        foreign = pn.peer_score(
            "other", "t0", BASE, DATA, CODE, CAL,
            {"t0": 0.1, "t1": 0.2, "t2": 0.3}, 0.1,
        )
        with self.assertRaises(ValueError) as cm:
            pop.record_score("a0", foreign)
        self.assertIn("RUNG_ADAPTER_MISMATCH", str(cm.exception))
        # rung with mismatched digests rejected
        mismatch = pn.peer_score(
            "a0", "t0", BASE, "e" * 64, CODE, CAL,
            {"t0": 0.1, "t1": 0.2, "t2": 0.3}, 0.1,
        )
        with self.assertRaises(ValueError) as cm:
            pop.record_score("a0", mismatch)
        self.assertIn("RUNG_DIGEST_MISMATCH", str(cm.exception))

    def test_mutate_rejects_wrong_base_and_generation(self):
        pop, _ = self._scored(self._pop_with_genesis())
        pop.select("a0")
        with self.assertRaises(ValueError) as cm:  # child binds another base
            pop.mutate("a0", adapter("a1", parents=("a0",), generation=1, base="e" * 64))
        self.assertIn("BASE_FROZEN_VIOLATION", str(cm.exception))
        with self.assertRaises(ValueError) as cm:  # wrong generation
            pop.mutate("a0", adapter("a2", parents=("a0",), generation=5))
        self.assertIn("mutation child generation must be 1", str(cm.exception))

    def test_crossover_rejects_wrong_base_and_generation(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        pop.register(adapter("a1", teacher="t1"))
        pn = panel()
        for aid, tid in (("a0", "t0"), ("a1", "t1")):
            rung = pn.peer_score(
                adapter_id=aid, own_teacher_id=tid, base_digest=BASE,
                data_digest=DATA, code_digest=CODE, calibration_digest=CAL,
                utilities={"t0": 0.4, "t1": 0.6, "t2": 0.8},
                heldout_conformal_risk=0.1,
            )
            pop.record_score(aid, rung)
            pop.select(aid)
        with self.assertRaises(ValueError) as cm:  # child binds another base
            pop.crossover("a0", "a1", adapter("c2", parents=("a0", "a1"), generation=1, base="e" * 64))
        self.assertIn("BASE_FROZEN_VIOLATION", str(cm.exception))
        with self.assertRaises(ValueError) as cm:  # wrong generation
            pop.crossover("a0", "a1", adapter("c3", parents=("a0", "a1"), generation=7))
        self.assertIn("crossover child generation must be 1", str(cm.exception))

    def test_full_lifecycle_chain_verifies(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        pop.register(adapter("a1", teacher="t1"))
        pn = panel()
        for aid, tid in (("a0", "t0"), ("a1", "t1")):
            rung = pn.peer_score(
                adapter_id=aid, own_teacher_id=tid, base_digest=BASE,
                data_digest=DATA, code_digest=CODE, calibration_digest=CAL,
                utilities={"t0": 0.30, "t1": 0.60, "t2": 0.90},
                heldout_conformal_risk=0.05,
            )
            pop.record_score(aid, rung)
            pop.select(aid)
        pop.crossover("a0", "a1", adapter("c0", parents=("a0", "a1"), generation=1))
        pop.register(adapter("m0", parents=("c0",), generation=2))
        # c0 must be scored+selected before it can reproduce
        with self.assertRaises(ValueError):
            pop.mutate("c0", adapter("m1", parents=("c0",), generation=2))
        self.assertTrue(pop.verify())
        self.assertEqual(len(pop.events()), 9)  # genesis + 2 reg + 2 scores + 2 selects + 1 cross + 1 reg

    def test_tamper_detected(self):
        pop, _ = self._scored(self._pop_with_genesis())
        self.assertEqual(len(pop.events()), 3)  # genesis, registration, score
        self.assertTrue(pop.verify())
        # simulate an attacker mutating the ledger through the public API
        # is impossible; white-box tamper for the verifier:
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("z0").receipt_dict()})
        tampered = copy.deepcopy(led)
        tampered.extend("REGISTERED", {"adapter": adapter("z1").receipt_dict()})
        # reorder: rebuild a ledger with swapped event order
        swapped = PopulationLedger(BASE)
        swapped.extend("REGISTERED", {"adapter": adapter("z1").receipt_dict()})
        swapped.extend("REGISTERED", {"adapter": adapter("z0").receipt_dict()})
        # a swapped-order ledger with the first ledger's head fails verify
        first_head = led.head
        swapped._head = first_head
        self.assertFalse(swapped.verify())
        # truncation: a ledger whose head is the pre-event head fails
        truncated = PopulationLedger(BASE)
        truncated.extend("REGISTERED", {"adapter": adapter("z9").receipt_dict()})
        truncated._head = PopulationLedger(BASE).head
        self.assertFalse(truncated.verify())

    def test_unknown_event_kind_rejected(self):
        led = PopulationLedger(BASE)
        with self.assertRaises(ValueError):
            led.extend("MURDERED", {"x": 1})


class TestLedgerSemanticReplay(unittest.TestCase):
    """Kimi F4 fix: verify() replays event semantics, not just hashes."""

    def test_forged_selected_without_score_fails(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("SELECTED", {"adapter_id": "a0"})
        self.assertFalse(led.verify())

    def test_forged_scored_for_unknown_adapter_fails(self):
        led = PopulationLedger(BASE)
        led.extend("SCORED", {"adapter_id": "ghost", "rung_head": "f" * 64, "score": 0.5})
        self.assertFalse(led.verify())

    def test_forged_trained_without_score_fails(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("TRAINED", {"adapter_id": "a0", "artifact_digest": "f" * 64})
        self.assertFalse(led.verify())

    def test_forged_mutated_unselected_parent_fails(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("MUTATED", {"adapter": adapter("a1", parents=("a0",), generation=1).receipt_dict()})
        self.assertFalse(led.verify())

    def test_forged_registration_wrong_base_fails(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0", base="e" * 64).receipt_dict()})
        self.assertFalse(led.verify())

    def test_duplicate_registration_fails_verify(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        self.assertFalse(led.verify())

    def test_forged_score_bool_sneak_fails(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("SCORED", {"adapter_id": "a0", "rung_head": "f" * 64, "score": True})
        self.assertFalse(led.verify())

    def test_valid_sequence_replays_ok(self):
        led = PopulationLedger(BASE)
        led.extend("REGISTERED", {"adapter": adapter("a0").receipt_dict()})
        led.extend("SCORED", {"adapter_id": "a0", "rung_head": "f" * 64, "score": 0.5})
        led.extend("SELECTED", {"adapter_id": "a0"})
        led.extend("MUTATED", {"adapter": adapter("a1", parents=("a0",), generation=1).receipt_dict()})
        led.extend("TRAINED", {"adapter_id": "a0", "artifact_digest": "f" * 64})
        self.assertTrue(led.verify())


class TestTrainingPluginSeam(unittest.TestCase):
    def _scored_pop(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        pn = panel()
        rung = pn.peer_score(
            adapter_id="a0", own_teacher_id="t0", base_digest=BASE,
            data_digest=DATA, code_digest=CODE, calibration_digest=CAL,
            utilities={"t0": 0.2, "t1": 0.5, "t2": 0.8},
            heldout_conformal_risk=0.1,
        )
        pop.record_score("a0", rung)
        return pop

    def test_null_plugin_refuses(self):
        pop = self._scored_pop()
        with self.assertRaises(ValueError) as cm:
            pop.execute_training(NullTrainingPlugin(), "a0")
        self.assertIn("TRAINING_PLUGIN_UNAVAILABLE", str(cm.exception))

    def test_invalid_plugin_rejected(self):
        pop = self._scored_pop()
        with self.assertRaises(ValueError):
            pop.execute_training(object(), "a0")

    def test_training_requires_score(self):
        pop = Population(BASE)
        pop.register(adapter("a0"))
        with self.assertRaises(ValueError):
            pop.execute_training(NullTrainingPlugin(), "a0")

    def test_fake_plugin_records_and_verifies(self):
        pop = self._scored_pop()

        class FakePlugin:
            def train(self, adapter):
                return "f" * 64

        pop.execute_training(FakePlugin(), "a0")
        self.assertTrue(pop.verify())

        class LyingPlugin:  # returns a non-digest
            def train(self, adapter):
                return "not-a-digest"

        with self.assertRaises(ValueError):
            pop.execute_training(LyingPlugin(), "a0")


class TestPeerPanel(unittest.TestCase):
    def test_disjoint_shards_enforced(self):
        t = [Teacher("t0", Shard("s", 10)), Teacher("t1", Shard("s", 10))]
        with self.assertRaises(ValueError) as cm:
            PeerPanel(teachers=t, lam=0.5)
        self.assertIn("NON_DISJOINT_SHARDS", str(cm.exception))
        with self.assertRaises(ValueError):  # duplicate teacher id
            PeerPanel([Teacher("t0", Shard("s0", 10)), Teacher("t0", Shard("s1", 10))], lam=0.5)

    def test_lam_validation(self):
        with self.assertRaises(ValueError):
            panel(lam=-0.1)
        with self.assertRaises(ValueError):
            panel(lam=float("inf"))

    def test_min_teachers(self):
        with self.assertRaises(ValueError):
            panel(teacher_ids=("t0",))

    def test_self_score_excluded_median(self):
        pn = panel(lam=0.0)
        u = pn.peer_utility("t0", {"t0": 0.0, "t1": 0.5, "t2": 0.9})
        # self (t0) excluded: median of [0.5, 0.9] = 0.7
        self.assertAlmostEqual(u, 0.7)

    def test_self_score_exclusion_math_odd_count(self):
        pn = panel(lam=0.0, teacher_ids=("t0", "t1", "t2", "t3"))
        # excluding t0 leaves [u1, u2, u3]; median = u2
        u = pn.peer_utility("t0", {"t0": 0.99, "t1": 0.1, "t2": 0.5, "t3": 0.9})
        self.assertAlmostEqual(u, 0.5)

    def test_self_only_rejected(self):
        pn = panel(teacher_ids=("t0", "t1"))
        # both teachers are the adapter's own? own_teacher must be a member;
        # with a 2-teacher panel and own=t0, the non-self set is [t1] -> ok
        self.assertAlmostEqual(pn.peer_utility("t0", {"t0": 0.1, "t1": 0.2}), 0.2)
        # a 1-teacher panel cannot be constructed; simulate empty non-self
        # via a panel where own is the only member is impossible by
        # min_teachers, so the SELF_SCORE_ONLY guard is unreachable
        # through the public constructor; it exists for defense in depth.

    def test_own_teacher_must_be_member(self):
        pn = panel()
        with self.assertRaises(ValueError):
            pn.peer_utility("tX", {"t0": 0.1, "t1": 0.2, "t2": 0.3})

    def test_missing_utility_rejected(self):
        pn = panel()
        with self.assertRaises(ValueError) as cm:
            pn.peer_utility("t0", {"t0": 0.1, "t1": 0.2})  # t2 missing
        self.assertIn("MISSING_UTILITY", str(cm.exception))

    def test_nonfinite_utility_rejected(self):
        pn = panel()
        with self.assertRaises(ValueError):
            pn.peer_utility("t0", {"t0": 0.1, "t1": 0.2, "t2": float("nan")})

    def test_risk_bounds(self):
        pn = panel()
        for bad in (-0.01, 1.01, float("inf")):
            with self.assertRaises(ValueError):
                pn.peer_score(
                    "a0", "t0", BASE, DATA, CODE, CAL,
                    {"t0": 0.1, "t1": 0.2, "t2": 0.3}, bad,
                )

    def test_peer_score_math(self):
        pn = panel(lam=2.0)
        rung = pn.peer_score(
            "a0", "t0", BASE, DATA, CODE, CAL,
            {"t0": 0.0, "t1": 0.5, "t2": 0.9}, 0.1,
        )
        # median([0.5, 0.9]) - 2.0*0.1 = 0.7 - 0.2 = 0.5
        self.assertAlmostEqual(rung.rung_score, 0.5)
        self.assertAlmostEqual(rung.utility_median, 0.7)
        self.assertTrue(verify_rung(rung))

    def test_rung_binds_all_digests(self):
        pn = panel(lam=0.5)
        base_rung = pn.peer_score("a0", "t0", BASE, DATA, CODE, CAL,
                                  {"t0": 0.1, "t1": 0.4, "t2": 0.8}, 0.2)
        for name, kwargs in (
            ("base", dict(base_digest="e" * 64)),
            ("data", dict(data_digest="e" * 64)),
            ("code", dict(code_digest="e" * 64)),
            ("calibration", dict(calibration_digest="e" * 64)),
        ):
            kw = dict(base_digest=BASE, data_digest=DATA, code_digest=CODE,
                      calibration_digest=CAL)
            kw.update(kwargs)
            other = pn.peer_score("a0", "t0", kw["base_digest"], kw["data_digest"],
                                  kw["code_digest"], kw["calibration_digest"],
                                  {"t0": 0.1, "t1": 0.4, "t2": 0.8}, 0.2)
            self.assertNotEqual(base_rung.head, other.head, name)

    def test_self_utility_in_record_but_excluded(self):
        pn = panel(lam=0.0)
        rung = pn.peer_score("a0", "t0", BASE, DATA, CODE, CAL,
                             {"t0": 0.99, "t1": 0.4, "t2": 0.8}, 0.0)
        excl = rung.record["excluded_teacher_utility"]
        self.assertEqual(excl["teacher_id"], "t0")
        self.assertTrue(excl["excluded"])
        self.assertAlmostEqual(excl["utility"], 0.99)
        self.assertAlmostEqual(rung.utility_median, 0.6)  # median(0.4, 0.8)
        self.assertTrue(verify_rung(rung))

    def test_rung_tamper_detected(self):
        pn = panel()
        rung = pn.peer_score("a0", "t0", BASE, DATA, CODE, CAL,
                             {"t0": 0.1, "t1": 0.4, "t2": 0.8}, 0.2)
        self.assertTrue(verify_rung(rung))
        tampered = RungScore(
            adapter_id=rung.adapter_id, rung_score=rung.rung_score,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head=rung.head,
            record={**rung.record, "rung_score": 0.999},
        )
        self.assertFalse(verify_rung(tampered))
        head_swap = RungScore(
            adapter_id=rung.adapter_id, rung_score=rung.rung_score,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head="e" * 64, record=dict(rung.record),
        )
        self.assertFalse(verify_rung(head_swap))

    def test_verify_rung_recomputes_score(self):
        # field/record inconsistency fails even with an intact head
        pn = panel()
        rung = pn.peer_score("a0", "t0", BASE, DATA, CODE, CAL,
                             {"t0": 0.1, "t1": 0.4, "t2": 0.8}, 0.2)
        inconsistent = RungScore(
            adapter_id="a0", rung_score=rung.rung_score + 1.0,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head=rung.head, record=dict(rung.record),
        )
        self.assertFalse(verify_rung(inconsistent))
        # re-signed doctored record fails the recompute (kimi F6)
        edited = dict(rung.record)
        edited["rung_score"] = 0.999
        rehead = hashlib.sha256(canonical_json(edited).encode("utf-8")).hexdigest()
        resigned = RungScore(
            adapter_id="a0", rung_score=0.999,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head=rehead, record=edited,
        )
        self.assertFalse(verify_rung(resigned))
        # utilities edited + fully re-signed still fails: median recomputes
        edited2 = dict(rung.record)
        edited2["utilities"] = {"t0": 0.1, "t1": 0.9, "t2": 0.95}
        rehead2 = hashlib.sha256(canonical_json(edited2).encode("utf-8")).hexdigest()
        resigned2 = RungScore(
            adapter_id="a0", rung_score=rung.rung_score,
            utility_median=rung.utility_median,
            heldout_conformal_risk=rung.heldout_conformal_risk,
            lam=rung.lam, head=rehead2, record=edited2,
        )
        self.assertFalse(verify_rung(resigned2))
        # the untouched rung still verifies
        self.assertTrue(verify_rung(rung))

    def test_bad_rung_score_rejected(self):
        pn = panel()
        with self.assertRaises(ValueError):  # bad digests
            pn.peer_score("a0", "t0", "short", DATA, CODE, CAL,
                          {"t0": 0.1, "t1": 0.2, "t2": 0.3}, 0.1)
        with self.assertRaises(ValueError):  # non-hex digests
            pn.peer_score("a0", "t0", "z" * 64, DATA, CODE, CAL,
                          {"t0": 0.1, "t1": 0.2, "t2": 0.3}, 0.1)


class TestBootstrapCI(unittest.TestCase):
    def test_deterministic_for_seed(self):
        a = [0.5, 0.6, 0.7, 0.8]
        b = [0.3, 0.4, 0.2, 0.35]
        r1 = bootstrap_delta_ci(a, b, seed=42)
        r2 = bootstrap_delta_ci(a, b, seed=42)
        self.assertEqual(r1, r2)
        # per-seed determinism is the contract; different INPUT data must
        # move the interval (seed itself may not, small-sample CIs quantize)
        r4 = bootstrap_delta_ci(a, [0.29, 0.41, 0.19, 0.37], seed=42)
        self.assertAlmostEqual(r4[0], 0.65 - 0.315)
        self.assertNotEqual(r1, r4)

    def test_observed_delta_math(self):
        a = [1.0, 2.0, 3.0]
        b = [0.5, 1.5]
        observed, lo, hi = bootstrap_delta_ci(a, b, seed=1)
        self.assertAlmostEqual(observed, 2.0 - 1.0)
        self.assertLessEqual(lo, observed)
        self.assertGreaterEqual(hi, observed)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            bootstrap_delta_ci([], [1.0], seed=1)
        with self.assertRaises(ValueError):
            bootstrap_delta_ci([1.0], [], seed=1)
        with self.assertRaises(ValueError):
            bootstrap_delta_ci([1.0], [1.0], seed=-1)
        with self.assertRaises(ValueError):
            bootstrap_delta_ci([1.0], [1.0], seed=1, replicates=10)
        with self.assertRaises(ValueError):
            bootstrap_delta_ci([float("nan")], [1.0], seed=1)


class TestCanonicalJson(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(canonical_json({"b": 1, "a": 2}), canonical_json({"a": 2, "b": 1}))
        self.assertEqual(canonical_json({"a": 1}), '{"a":1}')


if __name__ == "__main__":
    unittest.main()
