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


def manifest(*rows, state="COMPLETE_OBSERVED_SCOPE", scope="TOKEN_VISIBLE"):
    return {
        "inventory_state": state,
        "collection_scope": scope,
        "rows": [
            {"type": "model", "asset": f"SZLHOLDINGS/{name}", "private": private}
            for name, private in rows
        ],
    }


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
    assets, state, scope = observed(("hidden", True))
    result = visibility.check(assets, set(), {}, NOW)
    assert result["undeclared_public"] == []
    assert (state, scope) == ("COMPLETE_OBSERVED_SCOPE", "TOKEN_VISIBLE")


def test_public_asset_without_a_declared_contract_is_a_violation():
    assets, _, _ = observed(("shown", False))
    result = visibility.check(assets, set(), {}, NOW)
    assert result["undeclared_public"] == [
        "SZLHOLDINGS/shown (no declared public contract)"
    ]


def test_allowlisted_public_asset_is_declared():
    assets, _, _ = observed(("shown", False))
    assert (
        visibility.check(assets, {"SZLHOLDINGS/shown"}, {}, NOW)["undeclared_public"]
        == []
    )


def test_live_review_deadline_holds_exposure_open():
    assets, _, _ = observed(("shown", False))
    deadlines = {"SZLHOLDINGS/shown": NOW + timedelta(days=7)}
    assert visibility.check(assets, set(), deadlines, NOW)["undeclared_public"] == []


def test_expired_review_deadline_cannot_renew_exposure():
    assets, _, _ = observed(("shown", False))
    deadlines = {"SZLHOLDINGS/shown": NOW - timedelta(seconds=1)}
    result = visibility.check(assets, set(), deadlines, NOW)
    assert result["expired_public_review"] == [
        "SZLHOLDINGS/shown (review deadline passed)"
    ]
    assert result["undeclared_public"] == []


def test_allowlisted_asset_that_is_private_is_reported():
    assets, _, _ = observed(("hidden", True))
    result = visibility.check(assets, {"SZLHOLDINGS/hidden"}, {}, NOW)
    assert result["allowlisted_but_private"] == ["SZLHOLDINGS/hidden"]


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "wrong"},
        {"schema": "szl.estate-visibility-policy/v1"},
        policy(public_allowlist="SZLHOLDINGS/a"),
        policy(public_allowlist=[""]),
        policy(public_allowlist=["SZLHOLDINGS/a", "SZLHOLDINGS/a"]),
        policy(public_pending_review=[{"asset": "SZLHOLDINGS/a"}]),
        policy(
            public_pending_review=[{"asset": "", "review_by": "2027-01-01T00:00:00Z"}]
        ),
        policy(
            public_pending_review=[
                {"asset": "SZLHOLDINGS/a", "review_by": "not-a-date"}
            ]
        ),
        policy(
            public_pending_review=[
                {"asset": "SZLHOLDINGS/a", "review_by": "2027-01-01T00:00:00Z"},
                {"asset": "SZLHOLDINGS/a", "review_by": "2027-01-01T00:00:00Z"},
            ]
        ),
        policy(
            public_allowlist=["SZLHOLDINGS/a"],
            public_pending_review=[
                {"asset": "SZLHOLDINGS/a", "review_by": "2027-01-01T00:00:00Z"}
            ],
        ),
    ],
)
def test_unusable_policy_is_rejected(payload):
    with pytest.raises(SystemExit):
        visibility.load_policy(payload)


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
        str(_write(tmp_path / "m.json", manifest(("hidden", True)))),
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


def test_cli_fails_on_undeclared_public(tmp_path, capsys):
    args = [
        "--manifest",
        str(_write(tmp_path / "m.json", manifest(("shown", False)))),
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
                manifest(("hidden", True), scope="ANONYMOUS_PUBLIC"),
            )
        ),
        "--policy",
        str(_write(tmp_path / "p.json", policy())),
        "--output",
        str(tmp_path / "r.json"),
    ]
    assert visibility.main(args) == 2
    assert "not TOKEN_VISIBLE" in capsys.readouterr().out
