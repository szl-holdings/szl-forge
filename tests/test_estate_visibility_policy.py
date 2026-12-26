"""Visibility is private by default; declared public contracts are the exception."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "estate_visibility", ROOT / "scripts" / "check_estate_visibility.py"
)
visibility = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(visibility)

NOW = datetime(2026, 12, 14, tzinfo=timezone.utc)



def complete_manifest(*rows, state="COMPLETE_OBSERVED_SCOPE", scope="TOKEN_VISIBLE"):
    built = []
    for name, private, kind in rows:
        built.append({
            "type": kind,
            "asset": f"SZLHOLDINGS/{name}",
            "private": private,
            "metadata_state": "AVAILABLE",
            "unavailable_fields": [],
            "revision_state": "PINNED",
            "hub_revision": "a" * 40,
        })
    by_type = {kind: sum(item["type"] == kind for item in built) for kind in ("model", "dataset", "space", "kernel")}
    return {
        "schema": "szl.estate-alignment-manifest/v2",
        "artifact_estate": "huggingface.co/SZLHOLDINGS",
        "inventory_state": state,
        "collection_scope": scope,
        "rows": built,
        "counts": {
            "total": len(built),
            "by_type": by_type,
            "metadata_unavailable": 0,
            "revision_unavailable": 0,
        },
        "collection": {
            kind: {"state": "COMPLETE", "pages": 1, "observed_rows": by_type[kind], "detail_failures": 0}
            for kind in by_type
        },
    }

def key(name, kind="model"):
    return f"{kind}/SZLHOLDINGS/{name}"


def manifest(*rows, state="COMPLETE_OBSERVED_SCOPE", scope="TOKEN_VISIBLE"):
    return {
        "inventory_state": state,
        "collection_scope": scope,
        "rows": [
            {"type": kind, "asset": f"SZLHOLDINGS/{name}", "private": private}
            for name, private, kind in rows
        ],
    }


def row(name, private, kind="model"):
    return (name, private, kind)


def policy(**fields):
    payload = {
        "schema": "szl.estate-visibility-policy/v1",
        "public_allowlist": [],
        "public_pending_review": [],
    }
    payload.update(fields)
    return payload


def observed(*rows, **kwargs):
    return visibility.observe(manifest(*rows, **kwargs))


def test_private_estate_passes():
    assets, state, scope = observed(row("hidden", True))
    result = visibility.check(assets, set(), {}, NOW)
    assert result["undeclared_public"] == []
    assert (state, scope) == ("COMPLETE_OBSERVED_SCOPE", "TOKEN_VISIBLE")


def test_public_asset_without_a_declared_contract_is_a_violation():
    assets, _, _ = observed(row("shown", False))
    result = visibility.check(assets, set(), {}, NOW)
    assert result["undeclared_public"] == [
        f"{key('shown')} (no declared public contract)"
    ]


def test_allowlisted_public_asset_is_declared():
    assets, _, _ = observed(row("shown", False))
    assert visibility.check(assets, {key("shown")}, {}, NOW)["undeclared_public"] == []


def test_live_review_deadline_holds_exposure_open():
    assets, _, _ = observed(row("shown", False))
    deadlines = {key("shown"): NOW + timedelta(days=7)}
    assert visibility.check(assets, set(), deadlines, NOW)["undeclared_public"] == []


def test_expired_review_deadline_cannot_renew_exposure():
    assets, _, _ = observed(row("shown", False))
    deadlines = {key("shown"): NOW - timedelta(seconds=1)}
    result = visibility.check(assets, set(), deadlines, NOW)
    assert result["expired_public_review"] == [
        f"{key('shown')} (review deadline passed)"
    ]
    assert result["undeclared_public"] == []


def test_allowlisted_asset_that_is_private_is_reported():
    assets, _, _ = observed(row("hidden", True))
    assert visibility.check(assets, {key("hidden")}, {}, NOW)[
        "allowlisted_but_private"
    ] == [key("hidden")]


def test_one_name_in_two_namespaces_is_two_assets():
    assets, _, _ = observed(
        row("wave-logs", False, "dataset"), row("wave-logs", True, "model")
    )
    assert assets == {
        key("wave-logs", "dataset"): False,
        key("wave-logs", "model"): True,
    }
    result = visibility.check(assets, {key("wave-logs", "model")}, {}, NOW)
    assert result["undeclared_public"] == [
        f"{key('wave-logs', 'dataset')} (no declared public contract)"
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "wrong"},
        {"schema": "szl.estate-visibility-policy/v1"},
        policy(public_allowlist="model/SZLHOLDINGS/a"),
        policy(public_allowlist=["model/SZLHOLDINGS/a"]),
        policy(public_allowlist=[{"asset": key("a")}]),
        policy(public_allowlist=[{"asset": key("a"), "contract": "   "}]),
        policy(public_allowlist=[{"asset": key("a"), "contract": "too short"}]),
        policy(public_allowlist=[{"asset": "", "contract": "a real public contract"}]),
        policy(
            public_allowlist=[
                {"asset": "SZLHOLDINGS/a", "contract": "a real public contract"}
            ]
        ),
        policy(
            public_allowlist=[
                {"asset": "widget/SZLHOLDINGS/a", "contract": "a real public contract"}
            ]
        ),
        policy(
            public_allowlist=[
                {"asset": key("a"), "contract": "a real public contract"},
                {"asset": key("a"), "contract": "a second contract claim"},
            ]
        ),
        policy(public_pending_review=[{"asset": key("a")}]),
        policy(
            public_pending_review=[
                {
                    "asset": "",
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings",
                }
            ]
        ),
        policy(
            public_pending_review=[
                {
                    "asset": "SZLHOLDINGS/a",
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings",
                }
            ]
        ),
        policy(
            public_pending_review=[
                {
                    "asset": key("a"),
                    "review_by": "not-a-date",
                    "owner": "szl-holdings",
                }
            ]
        ),
        policy(
            public_pending_review=[
                {
                    "asset": key("a"),
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings",
                },
                {
                    "asset": key("a"),
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings",
                },
            ]
        ),
        policy(
            public_allowlist=[
                {"asset": key("a"), "contract": "a real public contract"}
            ],
            public_pending_review=[
                {
                    "asset": key("a"),
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings",
                }
            ],
        ),
    ],
)
def test_unusable_policy_is_rejected(payload):
    with pytest.raises(SystemExit):
        visibility.load_policy(payload)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"owner": None}, id="null"),
        pytest.param({"owner": ""}, id="empty"),
        pytest.param({"owner": " \t\n"}, id="whitespace"),
        pytest.param({"owner": 7}, id="number"),
        pytest.param({"owner": True}, id="boolean"),
        pytest.param({"owner": ["szl-holdings"]}, id="list"),
        pytest.param({"owner": {"name": "szl-holdings"}}, id="object"),
    ],
)
def test_pending_review_requires_a_named_owner(fields):
    entry = {"asset": key("shown"), "review_by": "2027-01-01T00:00:00Z"}
    entry.update(fields)
    with pytest.raises(SystemExit, match="PENDING_REVIEW_ENTRY_NEEDS_OWNER"):
        visibility.load_policy(policy(public_pending_review=[entry]))


def test_pending_review_with_an_owner_keeps_its_deadline():
    allow, deadlines = visibility.load_policy(
        policy(
            public_pending_review=[
                {
                    "asset": key("shown"),
                    "review_by": "2027-01-01T00:00:00Z",
                    "owner": "szl-holdings/szl-forge",
                }
            ]
        )
    )
    assert allow == set()
    assert deadlines == {key("shown"): datetime(2027, 1, 1, tzinfo=timezone.utc)}
    result = visibility.check({key("shown"): False}, allow, deadlines, NOW)
    assert result["undeclared_public"] == []
    assert result["expired_public_review"] == []


def test_a_declared_contract_is_accepted():
    allow, deadlines = visibility.load_policy(
        policy(
            public_allowlist=[
                {"asset": key("a"), "contract": "public product surface for vertical a"}
            ]
        )
    )
    assert allow == {key("a")} and deadlines == {}


@pytest.mark.parametrize(
    "rows",
    [
        [{"type": "widget", "asset": "SZLHOLDINGS/a", "private": False}],
        [{"type": "model", "asset": "no-slash", "private": False}],
        [{"type": "model", "asset": "SZLHOLDINGS/a"}],
        [{"type": "model", "asset": "SZLHOLDINGS/a", "private": "yes"}],
        [
            {"type": "model", "asset": "SZLHOLDINGS/a", "private": False},
            {"type": "model", "asset": "SZLHOLDINGS/a", "private": True},
        ],
    ],
)
def test_unknown_visibility_is_never_assumed_private(rows):
    with pytest.raises(SystemExit):
        visibility.observe({"rows": rows})


def test_committed_policy_parses():
    allow, deadlines = visibility.load_policy(
        json.loads(
            (ROOT / "publishing/estate-visibility-policy.json").read_text(
                encoding="utf-8"
            )
        )
    )
    assert isinstance(allow, set) and isinstance(deadlines, dict)


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_passes_a_fully_declared_private_estate(tmp_path, capsys):
    args = [
        "--manifest",
        str(_write(tmp_path / "m.json", complete_manifest(row("hidden", True)))),
        "--policy",
        str(_write(tmp_path / "p.json", policy())),
        "--output",
        str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 0
    capsys.readouterr()
    assert (
        json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["state"] == "PASS"
    )


def test_cli_rejects_ownerless_pending_review_without_writing_a_receipt(tmp_path):
    receipt = tmp_path / "r.json"
    args = [
        "--manifest",
        str(_write(tmp_path / "m.json", manifest(row("shown", False)))),
        "--policy",
        str(
            _write(
                tmp_path / "p.json",
                policy(
                    public_pending_review=[
                        {"asset": key("shown"), "review_by": "2027-01-01T00:00:00Z"}
                    ]
                ),
            )
        ),
        "--output",
        str(receipt),
    ]
    with pytest.raises(SystemExit, match="PENDING_REVIEW_ENTRY_NEEDS_OWNER"):
        visibility.main(args)
    assert not receipt.exists()


def test_cli_fails_on_undeclared_public(tmp_path, capsys):
    args = [
        "--manifest",
        str(_write(tmp_path / "m.json", manifest(row("shown", False)))),
        "--policy",
        str(_write(tmp_path / "p.json", policy())),
        "--output",
        str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 2
    assert (
        json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["state"] == "HOLD"
    )
    capsys.readouterr()


def test_cli_refuses_an_anonymous_collection(tmp_path, capsys):
    args = [
        "--manifest",
        str(
            _write(
                tmp_path / "m.json",
                manifest(row("hidden", True), scope="ANONYMOUS_PUBLIC"),
            )
        ),
        "--policy",
        str(_write(tmp_path / "p.json", policy())),
        "--output",
        str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 2
    assert "not TOKEN_VISIBLE" in capsys.readouterr().out


def test_claimed_complete_without_coverage_is_hold(tmp_path, capsys):
    args = [
        "--manifest", str(_write(tmp_path / "m.json", manifest(row("hidden", True)))),
        "--policy", str(_write(tmp_path / "p.json", policy())),
        "--output", str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 2
    assert json.loads((tmp_path / "r.json").read_text())["state"] == "HOLD"
    capsys.readouterr()


def test_empty_collection_is_not_a_pass(tmp_path, capsys):
    doc = complete_manifest()
    args = [
        "--manifest", str(_write(tmp_path / "m.json", doc)),
        "--policy", str(_write(tmp_path / "p.json", policy())),
        "--output", str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 2
    capsys.readouterr()


def test_count_mismatch_is_incomplete(tmp_path):
    doc = complete_manifest(row("hidden", True))
    doc["counts"]["total"] = 9
    assert visibility.complete_inventory(doc) is False
