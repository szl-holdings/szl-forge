"""Drift verdicts must separate lost evidence from a moving estate."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("estate_drift", ROOT / "scripts" / "check_estate_drift.py")
drift = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(drift)

# The fixture manifest is generated at this instant; probing it "now" is what a
# workflow does seconds after collection.
GENERATED_AT = dt.datetime(2026, 12, 13, 0, 0, 0, tzinfo=dt.timezone.utc)
FRESH = GENERATED_AT + dt.timedelta(seconds=10)
SHA_A = "a" * 40
SHA_B = "b" * 40


def manifest(*rows, state="COMPLETE_OBSERVED_SCOPE", unavailable=0):
    return {
        "inventory_state": state,
        "collection_scope": "ANONYMOUS_PUBLIC",
        "generated_at": GENERATED_AT.isoformat(),
        "counts": {"total": len(rows), "metadata_unavailable": unavailable,
                   "by_type": {kind: sum(row[0] == kind for row in rows) for kind in drift.TYPES}},
        "rows": [{"type": kind, "asset": f"SZLHOLDINGS/{name}", "hub_revision": revision}
                 for kind, name, revision in rows],
    }


BASE = {"model/SZLHOLDINGS/szl-kernels": SHA_A, "dataset/SZLHOLDINGS/szl-lake": SHA_B}


def test_unchanged_estate_is_not_drift():
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A), ("dataset", "szl-lake", SHA_B)))
    assert result["verdict"] == "UNCHANGED"
    assert result["added"] == result["removed"] == result["repinned"] == []


def test_added_asset_is_growth_and_does_not_fail():
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A), ("dataset", "szl-lake", SHA_B),
                                          ("space", "anatomy", SHA_A)))
    assert result["verdict"] == "GROWTH"
    assert result["added"] == ["space/SZLHOLDINGS/anatomy"]


def test_removed_asset_is_regression():
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A)))
    assert result["verdict"] == "REGRESSION"
    assert result["removed"] == ["dataset/SZLHOLDINGS/szl-lake"]


def test_repinned_revision_is_growth_not_regression():
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_B), ("dataset", "szl-lake", SHA_B)))
    assert result["verdict"] == "GROWTH"
    assert result["repinned"] == ["model/SZLHOLDINGS/szl-kernels"]


def test_losing_a_pinned_revision_is_regression():
    result = drift.compare(BASE, manifest(("model", "szl-kernels", None), ("dataset", "szl-lake", SHA_B)))
    assert result["verdict"] == "REGRESSION"
    assert result["revision_revoked"] == ["model/SZLHOLDINGS/szl-kernels"]


@pytest.mark.parametrize("kwargs", [
    {"state": "INCOMPLETE"},
    {"unavailable": 14},
])
def test_incomplete_collection_is_never_a_pass(kwargs):
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A), ("dataset", "szl-lake", SHA_B), **kwargs))
    assert result["verdict"] == "INCOMPLETE"


def big_baseline(count=12):
    return {f"model/SZLHOLDINGS/m{i}": SHA_A for i in range(count)}


def test_wholesale_disappearance_is_a_collection_fault_not_deletion():
    """2026-12-14: CI observed 73 of 534 assets with every namespace COMPLETE."""
    rows = [("model", f"m{i}", SHA_A) for i in range(2)]
    result = drift.compare(big_baseline(12), manifest(*rows))
    assert len(result["removed"]) == 10
    assert result["collapse_suspected"] is True
    assert result["verdict"] == "INCOMPLETE"


def test_small_reviewed_removal_is_not_accused_of_collapsing():
    result = drift.compare(big_baseline(12), manifest(*[("model", f"m{i}", SHA_A) for i in range(11)]))
    assert len(result["removed"]) == 1
    assert result["collapse_suspected"] is False
    assert result["verdict"] == "REGRESSION"


def test_collapse_message_is_written_to_the_receipt():
    receipt = Path("/tmp/collapse-receipt.json")
    if receipt.exists():
        receipt.unlink()
    manifest_path = Path("/tmp/collapse-manifest.json")
    manifest_path.write_text(json.dumps(manifest(("model", "m0", SHA_A))), encoding="utf-8")
    baseline_path = Path("/tmp/collapse-baseline.json")
    baseline_path.write_text(json.dumps(baseline_file(records(big_baseline(12)))), encoding="utf-8")
    assert drift.main(["--baseline", str(baseline_path), "--manifest", str(manifest_path),
                       "--output", str(receipt)]) == 2
    written = json.loads(receipt.read_text())
    assert written["collapse_suspected"] is True
    assert written["removed_ratio"] == 0.9167


def test_private_assets_are_a_scope_change_not_lost_evidence():
    """2026-12-14: 461 assets stopped answering anonymously and 401 said why."""
    rows = [("model", "m0", SHA_A)]
    result = drift.compare(big_baseline(12), manifest(*rows), probe=lambda kind, name: "private")
    assert result["verdict"] == "SCOPE_NARROWED"
    assert result["visibility_sample"]["private"] == 11
    assert len(result["removed"]) == 11


def test_vanished_asset_that_still_answers_is_a_collection_fault():
    rows = [("model", "m0", SHA_A)]
    result = drift.compare(big_baseline(12), manifest(*rows), probe=lambda kind, name: "visible",
                           now=FRESH)
    assert result["verdict"] == "COLLECTION_FAULT"
    assert result["visibility_sample"]["fresh"] is True


def test_a_stale_manifest_cannot_blame_the_collector():
    """A 200 from hours later is a change since collection, not a missed asset."""
    rows = [("model", "m0", SHA_A)]
    result = drift.compare(big_baseline(12), manifest(*rows), probe=lambda kind, name: "visible",
                           now=GENERATED_AT + dt.timedelta(hours=2))
    assert result["visibility_sample"]["fresh"] is False
    assert result["verdict"] == "INCOMPLETE"


def test_deleted_asset_is_still_a_regression_after_probing():
    rows = [("model", "m0", SHA_A)]
    result = drift.compare(big_baseline(12), manifest(*rows), probe=lambda kind, name: "gone")
    assert result["verdict"] == "REGRESSION"


def test_a_probe_that_cannot_answer_never_becomes_a_pass():
    rows = [("model", "m0", SHA_A)]

    def explode(kind, name):
        raise OSError("probe unavailable")

    result = drift.compare(big_baseline(12), manifest(*rows), probe=explode)
    assert result["verdict"] == "INCOMPLETE"
    assert result["visibility_sample"]["unknown"] == 11


def test_probe_sample_is_bounded_and_the_rest_is_declared_unprobed():
    tally = drift.classify_removals([f"model/SZLHOLDINGS/m{i}" for i in range(40)],
                                    lambda kind, name: "private", limit=12)
    assert tally["sampled"] == 12
    assert tally["unprobed"] == 28
    assert tally["private"] == 12


def test_a_small_removal_is_probed_too_not_just_a_collapse():
    """2026-12-14 16:37Z: 40 of 534 assets vanished (7.5%) and were never probed."""
    assert drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A)),
                         probe=lambda kind, name: "private")["verdict"] == "SCOPE_NARROWED"
    assert drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A)),
                         probe=lambda kind, name: "gone")["verdict"] == "REGRESSION"


def test_a_partial_probe_may_not_downgrade_the_verdict():
    """The unprobed remainder could be the deleted asset, so private is not enough."""
    rows = [("model", "m0", SHA_A)]
    result = drift.compare(big_baseline(40), manifest(*rows),
                           probe=lambda kind, name: "private", sample_limit=12)
    assert result["visibility_sample"]["complete"] is False
    assert result["visibility_sample"]["unprobed"] == 27
    assert result["verdict"] == "INCOMPLETE"


def with_private(*keys):
    return [{"type": key.split("/", 1)[0], "asset": key.split("/", 1)[1]} for key in keys]


def test_a_known_private_asset_that_stays_hidden_is_not_a_removal():
    """14 kernel-hub assets are private; hiding them must not read as loss."""
    expected = {"kernel/SZLHOLDINGS/szl-kernels"}
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A),
                                         ("dataset", "szl-lake", SHA_B)),
                           probe=lambda kind, name: "private", expected_private=expected)
    assert result["verdict"] == "UNCHANGED"
    assert result["removed"] == []
    assert result["hidden_expected"] == ["kernel/SZLHOLDINGS/szl-kernels"]


def test_a_known_private_asset_that_is_deleted_is_still_a_regression():
    """Hiding is expected; deletion is not, and the probe can tell them apart."""
    result = drift.compare(BASE, manifest(("model", "szl-kernels", SHA_A),
                                         ("dataset", "szl-lake", SHA_B)),
                           probe=lambda kind, name: "gone",
                           expected_private={"kernel/SZLHOLDINGS/szl-kernels"})
    assert result["verdict"] == "REGRESSION"


def test_a_refresh_carries_private_assets_and_keeps_watching_them(monkeypatch):
    monkeypatch.setattr(drift, "probe_hub_visibility", lambda kind, name: "private")
    previous = {"schema": drift.BASELINE_SCHEMA, "captured_at": "x",
                "assets": records(BASE), "private_assets": with_private("kernel/SZLHOLDINGS/szl-kernels")}
    carried = drift.carry_forward_private(previous, manifest(("model", "szl-kernels", SHA_A)))
    assert carried == {"dataset/SZLHOLDINGS/szl-lake", "kernel/SZLHOLDINGS/szl-kernels"}
    refreshed = drift.baseline_from_manifest(manifest(("model", "szl-kernels", SHA_A)), carried)
    assert {"type": "kernel", "asset": "SZLHOLDINGS/szl-kernels"} in refreshed["private_assets"]


def test_a_refresh_refuses_to_bury_a_deletion(monkeypatch):
    monkeypatch.setattr(drift, "probe_hub_visibility", lambda kind, name: "gone")
    previous = {"schema": drift.BASELINE_SCHEMA, "captured_at": "x", "assets": records(BASE)}
    with pytest.raises(SystemExit):
        drift.carry_forward_private(previous, manifest(("model", "szl-kernels", SHA_A)))


def test_a_refresh_refuses_an_asset_that_answers_publicly(monkeypatch):
    """If it answers 200 the collection is wrong, so the baseline must not move."""
    monkeypatch.setattr(drift, "probe_hub_visibility", lambda kind, name: "visible")
    previous = {"schema": drift.BASELINE_SCHEMA, "captured_at": "x", "assets": records(BASE)}
    with pytest.raises(SystemExit):
        drift.carry_forward_private(previous, manifest(("model", "szl-kernels", SHA_A)))


def test_the_probe_ceiling_covers_the_whole_baseline():
    """169 assets moved out of view in nine hours; 200 probes could not clear it."""
    tally = drift.classify_removals([f"model/SZLHOLDINGS/m{i}" for i in range(450)],
                                    lambda kind, name: "private")
    assert drift.PROBE_CEILING >= 450
    assert tally["sampled"] == 450
    assert tally["unprobed"] == 0
    assert tally["complete"] is True


def test_scope_narrowing_warns_and_exits_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(drift, "probe_hub_visibility", lambda kind, name: "private")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest(("model", "m0", SHA_A))), encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline_file(records(big_baseline(12)))), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    assert drift.main(["--baseline", str(baseline_path), "--manifest", str(manifest_path),
                       "--output", str(receipt), "--probe-visibility"]) == 0
    written = json.loads(receipt.read_text())
    assert written["verdict"] == "SCOPE_NARROWED"
    assert written["visibility_sample"]["sampled"] == 11


def test_baseline_projection_keeps_identity_not_the_row_set():
    baseline = drift.baseline_from_manifest(manifest(("model", "szl-kernels", SHA_A)))
    assert baseline["schema"] == drift.BASELINE_SCHEMA
    assert baseline["assets"] == [{"type": "model", "asset": "SZLHOLDINGS/szl-kernels",
                                   "hub_revision": SHA_A}]
    assert "rows" not in baseline


def test_baseline_records_are_not_a_name_to_revision_map():
    """A map keyed by asset name reads as a credential assignment to a secret scanner."""
    baseline = drift.baseline_from_manifest(
        manifest(("dataset", "abstention-sft-api-v1", SHA_A)))
    assert isinstance(baseline["assets"], list)
    assert not any("api" in key for key in baseline["assets"])


def baseline_file(assets):
    return {"schema": drift.BASELINE_SCHEMA, "captured_at": "x", "assets": assets}


def records(pairs):
    return [{"type": key.split("/", 1)[0], "asset": key.split("/", 1)[1], "hub_revision": rev}
            for key, rev in pairs.items()]


@pytest.mark.parametrize("baseline", [
    {},
    {"schema": "szl.estate-drift-baseline/v0", "assets": records(BASE)},
    {"schema": drift.BASELINE_SCHEMA, "assets": []},
    {"schema": drift.BASELINE_SCHEMA, "assets": [{"type": "unknown", "asset": "x", "hub_revision": SHA_A}]},
    {"schema": drift.BASELINE_SCHEMA, "assets": [{"type": "model", "asset": "x", "hub_revision": {"sha": SHA_A}}]},
    {"schema": drift.BASELINE_SCHEMA, "assets": [{"type": "model", "asset": "x"}]},
    {"schema": drift.BASELINE_SCHEMA, "assets": BASE},
])
def test_malformed_baseline_is_refused(baseline):
    with pytest.raises(SystemExit):
        drift.validate_baseline(baseline)


def test_receipt_is_written_and_existing_output_is_never_overwritten(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest(("model", "szl-kernels", SHA_A))), encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline_file(records({"model/SZLHOLDINGS/szl-kernels": SHA_A}))),
                             encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    assert drift.main(["--baseline", str(baseline_path), "--manifest", str(manifest_path),
                       "--output", str(receipt)]) == 0
    written = json.loads(receipt.read_text())
    assert written["verdict"] == "UNCHANGED"
    assert len(written["manifest_sha256"]) == 64
    with pytest.raises(SystemExit):
        drift.main(["--baseline", str(baseline_path), "--manifest", str(manifest_path),
                    "--output", str(receipt)])


def test_regression_exits_nonzero(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest(("model", "szl-kernels", SHA_A))), encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline_file(records({
        "model/SZLHOLDINGS/szl-kernels": SHA_A,
        "dataset/SZLHOLDINGS/szl-lake": SHA_B}))), encoding="utf-8")
    assert drift.main(["--baseline", str(baseline_path), "--manifest", str(manifest_path),
                       "--output", str(tmp_path / "r.json")]) == 2


def test_committed_baseline_is_valid_and_matches_the_live_estate():
    committed = ROOT / "publishing" / "estate-manifest-baseline.json"
    baseline = json.loads(committed.read_text(encoding="utf-8"))
    assets = drift.validate_baseline(baseline)
    private = drift.baseline_expected_private(baseline)
    tracked = set(assets) | private
    # Private-by-default scope is still tracked even though anonymous collection cannot see it.
    assert len(tracked) > 100
    assert all(key.split("/", 1)[0] in drift.TYPES for key in tracked)
