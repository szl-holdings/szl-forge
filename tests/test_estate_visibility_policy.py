"""Visibility is private by default; declared public contracts are the exception."""

from __future__ import annotations

import importlib.util
import json
import os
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


def key(name, kind="model"):
    return f"{kind}/SZLHOLDINGS/{name}"


GENERATOR = importlib.util.spec_from_file_location(
    "estate_generator", ROOT / "scripts" / "generate_estate_manifest.py"
)
generator = importlib.util.module_from_spec(GENERATOR)
GENERATOR.loader.exec_module(generator)


def manifest(*rows, state="COMPLETE_OBSERVED_SCOPE", scope="TOKEN_VISIBLE"):
    inventory = {kind: [] for kind in generator.KINDS}
    for name, private, kind in rows:
        inventory[kind].append(
            {
                "id": f"SZLHOLDINGS/{name}",
                "private": private,
                "sha": "a" * 40,
                "siblings": [],
                "files": [],
            }
        )
    coverage = {
        kind: {"state": "COMPLETE", "pages": 1, "observed_rows": len(items)}
        for kind, items in inventory.items()
    }
    coverage["kernel"]["detail_failures"] = 0
    result = generator.build_manifest(inventory, coverage, {}, authenticated=True)
    result.update(inventory_state=state, collection_scope=scope)
    return result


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


@pytest.mark.skipif(os.name != "posix", reason="POSIX file mode contract")
def test_detailed_visibility_receipt_is_created_owner_only(tmp_path):
    output = tmp_path / "owner.json"
    args = [
        "--manifest", str(_write(tmp_path / "inventory.json", manifest(row("hidden", True)))),
        "--policy", str(_write(tmp_path / "policy.json", policy(public_allowlist=[
            {"asset": key("hidden"), "contract": "synthetic test contract"}
        ]))),
        "--output", str(output),
    ]
    previous = os.umask(0o022)
    try:
        assert visibility.main(args) == 0
    finally:
        os.umask(previous)
    assert output.stat().st_mode & 0o777 == 0o600
    assert json.loads(output.read_text())["allowlisted_but_private"] == [key("hidden")]


def test_cli_passes_a_fully_declared_private_estate(tmp_path, capsys):
    args = [
        "--manifest",
        str(_write(tmp_path / "m.json", manifest(row("hidden", True)))),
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


def run_aggregate(tmp_path, data, rules=None, *, batch=False):
    output = tmp_path / "receipt.json"
    code = visibility.main(
        [
            "--counts-only",
            *(["--verify-private-batch"] if batch else []),
            "--manifest",
            str(_write(tmp_path / "inventory.json", data)),
            "--policy",
            str(_write(tmp_path / "policy.json", rules or policy())),
            "--output",
            str(output),
        ]
    )
    return code, json.loads(output.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "path, invalid",
    [
        (("schema",), "other"),
        (("artifact_estate",), "huggingface.co/OTHER"),
        (("inventory_state",), "INCOMPLETE"),
        (("counts", "total"), True),
        (("counts", "by_type", "model"), 0),
        (("counts", "metadata_unavailable"), 1),
        (("counts", "revision_unavailable"), 1),
        (("collection", "model", "pages"), 0),
        (("collection", "dataset"), None),
        (("collection", "space", "state"), "PARTIAL"),
        (("collection", "kernel", "detail_failures"), 1),
        (("collection", "model", "observed_rows"), 2),
        (("rows", 0, "metadata_state"), "UNAVAILABLE_REQUIRED_FIELDS"),
        (("rows", 0, "unavailable_fields"), ["siblings"]),
        (("rows", 0, "hub_revision"), "main"),
        (("rows", 0, "revision_state"), "UNAVAILABLE"),
    ],
)
def test_inconsistent_evidence_cannot_pass(tmp_path, path, invalid):
    data = manifest(row("hidden", True))
    target = data
    for field in path[:-1]:
        target = target[field]
    target[path[-1]] = invalid
    code, receipt = run_aggregate(tmp_path, data)
    assert code == 2 and receipt["state"] == "HOLD"
    assert receipt["complete_inventory"] is False


def test_empty_authenticated_estate_cannot_pass(tmp_path):
    code, receipt = run_aggregate(tmp_path, manifest())
    assert code == 2 and receipt["state"] == "HOLD"


def test_private_names_never_reach_ci_receipts_or_errors(tmp_path, capsys):
    data = manifest(row("hidden-one", True), row("hidden-two", True, "kernel"))
    rules = policy(
        public_allowlist=[
            {"asset": key("hidden-one"), "contract": "synthetic test contract"}
        ],
        public_pending_review=[
            {
                "asset": key("hidden-two", "kernel"),
                "owner": "fixture",
                "review_by": "2027-01-01T00:00:00Z",
            }
        ],
    )
    code, receipt = run_aggregate(tmp_path, data, rules)
    assert code == 0 and receipt["state"] == "PASS"
    assert receipt["counts"]["pending_private"] == 1
    assert receipt["counts"]["allowlisted_but_private"] == 1
    assert "hidden-" not in json.dumps(receipt) + capsys.readouterr().out
    data["rows"][0]["private"] = None
    with pytest.raises(SystemExit, match="^manifest: UNKNOWN_VISIBILITY$"):
        visibility.observe(data)


def test_aggregate_keeps_undeclared_public_hold(tmp_path):
    code, receipt = run_aggregate(tmp_path, manifest(row("unexpected", False)))
    assert code == 2 and receipt["counts"]["undeclared_public"] == 1
    assert "unexpected" not in json.dumps(receipt)


@pytest.mark.parametrize("undeclared, expired, hidden", [(3, 2, 1), (2, 3, 2), (0, 0, 3)])
def test_visibility_detail_limits_are_independent(
    tmp_path, monkeypatch, undeclared, expired, hidden
):
    monkeypatch.setattr(visibility, "ASSET_LIMIT", 2)
    data = manifest(
        *(row(f"unknown-{i}", False) for i in range(undeclared)),
        *(row(f"expired-{i}", False) for i in range(expired)),
        *(row(f"hidden-{i}", True) for i in range(hidden)),
    )
    rules = policy(
        public_allowlist=[
            {"asset": key(f"hidden-{i}"), "contract": "synthetic test contract"}
            for i in range(hidden)
        ],
        public_pending_review=[
            {
                "asset": key(f"expired-{i}"),
                "owner": "fixture",
                "review_by": "2000-01-01T00:00:00Z",
            }
            for i in range(expired)
        ],
    )
    output = tmp_path / "owner.json"
    code = visibility.main(
        [
            "--manifest", str(_write(tmp_path / "m.json", data)),
            "--policy", str(_write(tmp_path / "p.json", rules)),
            "--output", str(output),
        ]
    )
    detail = json.loads(output.read_text(encoding="utf-8"))
    ci_code, aggregate = run_aggregate(tmp_path, data, rules)
    assert ci_code == code == (2 if undeclared or expired else 0)
    assert aggregate["counts"] == detail["counts"]
    for field, count in (
        ("undeclared_public", undeclared),
        ("expired_public_review", expired),
        ("allowlisted_but_private", hidden),
    ):
        assert detail["counts"][field] == count
        assert len(detail[field]) == min(count, 2)
        assert detail[f"{field}_truncated"] is (count > 2)
        assert field not in aggregate and f"{field}_truncated" not in aggregate
    assert "SZLHOLDINGS/" not in json.dumps(aggregate)


def test_foreign_namespace_is_rejected():
    data = manifest(row("hidden", True))
    data["rows"][0]["asset"] = "OTHER/hidden"
    with pytest.raises(SystemExit, match="MALFORMED_ROW_IDENTITY"):
        visibility.observe(data)


def test_visibility_workflow_keeps_inventory_off_artifact_and_token_off_pr():
    workflow = (ROOT / ".github/workflows/estate-manifest-drift.yml").read_text(
        encoding="utf-8"
    )
    contracts, protected = workflow.split("\n  visibility:\n")
    assert "tests/test_estate_visibility_policy.py" in contracts.split("\n  drift:")[0]
    assert "HF_ORG_TOKEN" not in contracts
    assert "github.ref == 'refs/heads/main' && github.ref_protected" in protected
    assert "check_estate_visibility.py --counts-only --verify-private-batch" in protected
    assert "|| echo" not in protected
    upload = protected.split("uses: actions/upload-artifact@")[1]
    assert "estate-visibility-receipt.json" in upload
    assert "estate-visibility.json" not in upload


def batch_documents():
    directory = ROOT / "publishing"

    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    return (
        read("hf-visibility-private-bulk-20261220.json"),
        read("hf-visibility-private-rollback-20261220.json"),
        read("estate-visibility-policy.json"),
    )


@pytest.mark.parametrize("case", ["private", "public", "unobserved"])
def test_batch_requires_every_explicit_private_observation(tmp_path, case):
    action, _, rules = batch_documents()
    rows = []
    for index, target in enumerate(action["assets"]):
        kind, _, name = target.split("/")
        if index == 0 and case == "unobserved":
            continue
        rows.append(row(name, not (index == 0 and case == "public"), kind))
    code, receipt = run_aggregate(tmp_path, manifest(*rows), rules, batch=True)
    assert receipt["counts"]["batch_targets"] == 386
    assert receipt["counts"]["batch_private"] == (386 if case == "private" else 385)
    assert receipt["counts"]["batch_public"] == int(case == "public")
    assert receipt["counts"]["batch_unobserved"] == int(case == "unobserved")
    assert receipt["state"] == ("PASS" if case == "private" else "HOLD")
    assert code == (0 if case == "private" else 2)
    assert "SZLHOLDINGS/" not in json.dumps(receipt)


@pytest.mark.parametrize("case", ["rollback", "duplicate", "policy", "target"])
def test_batch_rejects_changes_to_the_reviewed_scope(case):
    action, rollback, rules = batch_documents()
    _, pending = visibility.load_policy(rules)
    if case == "rollback":
        rollback["assets"].pop()
    elif case == "duplicate":
        action["assets"][0] = action["assets"][1]
        rollback["assets"] = action["assets"]
    elif case == "policy":
        action["policy_commit"] = "0" * 40
    else:
        pending.pop(action["assets"][0])
    with pytest.raises(SystemExit, match="^batch:"):
        visibility.private_batch_counts(action, rollback, pending, {})


def test_missing_targets_are_typed_and_names_stay_out_of_ci(tmp_path, capsys):
    action, _, rules = batch_documents()
    kinds = ("dataset", "kernel", "model", "space")
    missing = {next(k for k in action["assets"] if k.startswith(t + "/")) for t in kinds}
    rows = []
    for key in action["assets"]:
        if key in missing:
            continue
        kind, _, name = key.split("/")
        rows.append(row(name, True, kind))
    # A differently typed listing for the same name cannot stand in for a missing asset.
    for key in sorted(missing):
        kind, _, name = key.split("/")
        other = next(t for t in kinds if t != kind and f"{t}/SZLHOLDINGS/{name}" not in action["assets"])
        rows.append(row(name, True, other))
    rows.extend(row("unlisted-fixture", False, kind) for kind in kinds)
    code, receipt = run_aggregate(tmp_path, manifest(*rows), rules, batch=True)
    assert code == 2 and receipt["state"] == "HOLD"
    counts = receipt["counts"]
    assert counts["batch_private"] == 382
    assert counts["batch_unobserved"] == counts["undeclared_public"] == 4
    for kind in kinds:
        assert counts[f"batch_unobserved_{kind}"] == 1
        assert counts[f"batch_public_{kind}"] == 0
        assert counts[f"undeclared_public_{kind}"] == 1
    assert "SZLHOLDINGS/" not in json.dumps(receipt) + capsys.readouterr().out
    assert "batch_unobserved_assets" not in receipt
    assert "batch_public_assets" not in receipt


@pytest.mark.parametrize("scope", ["TOKEN_VISIBLE", "ANONYMOUS_PUBLIC", "INCOMPLETE"])
def test_detailed_target_lists_require_complete_authenticated_inputs(tmp_path, capsys, scope):
    action, _, rules = batch_documents()
    first, second, *rest = action["assets"]
    data = manifest(
        *(row(k.split("/")[-1], k != second, k.split("/")[0]) for k in [second, *rest])
    )
    if scope == "INCOMPLETE":
        data["collection"]["space"]["state"] = "PARTIAL"
    else:
        data["collection_scope"] = scope
    out = tmp_path / "restricted.json"
    code = visibility.main([
        "--manifest", str(_write(tmp_path / "inventory.json", data)),
        "--policy", str(_write(tmp_path / "policy.json", rules)),
        "--verify-private-batch", "--output", str(out),
    ])
    receipt = json.loads(out.read_text(encoding="utf-8"))
    assert code == 2 and receipt["state"] == "HOLD"
    assert receipt["counts"]["batch_public_" + second.split("/")[0]] == 1
    assert "SZLHOLDINGS/" not in capsys.readouterr().out
    if scope == "TOKEN_VISIBLE":
        assert receipt["batch_unobserved_assets"] == [first]
        assert receipt["batch_public_assets"] == [second]
    else:
        assert "batch_unobserved_assets" not in receipt
        assert "batch_public_assets" not in receipt
