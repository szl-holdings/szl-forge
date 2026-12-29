# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for the OAC Hub publisher and its workflow.

Every Hub interaction here is a synthetic fake; nothing touches the network.
Git reads use either an in-memory fake tree or the real checkout at HEAD.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools import publish_oac_hub as publisher

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "publish-oac-hub.yml"
SOURCE = "a" * 40
PARENT = "b" * 40
NEW = "c" * 40
BASE = "d" * 40
CREATED = "e" * 40
MAIN = "refs/heads/main"
MODEL = publisher.PROFILES["oac-v1-model"]
DATASET = publisher.PROFILES["oac-v1-dataset"]
V2_MODEL = publisher.PROFILES["oac-v2-model"]
CREATE_ONLY = dataclasses.replace(MODEL, allow_create=True, replace_paths=frozenset())
# Exercise the generic create path without granting the published v2 profile create authority.
CREATE_V2 = dataclasses.replace(V2_MODEL, allow_create=True, replace_paths=frozenset())
CARD = b"---\nlicense: apache-2.0\n---\n\n# Synthetic card\n"
NEW_CARD = b"---\nlicense: apache-2.0\n---\n\n# Synthetic card, revised\n"
PUBLISH_IF = (
    "github.ref == 'refs/heads/main' && "
    "github.event_name == 'workflow_dispatch' && inputs.publish"
)
V2_PUBLISH_IF = (
    "github.ref == 'refs/heads/main' && "
    "github.event_name == 'workflow_dispatch' && inputs.publish"
)
WATCHED_PATHS = [
    "clinical-gateway/huggingface/**",
    "ops-health/huggingface/**",
    "publishing/oac-ops-health-v2/**",
    "tools/publish_oac_hub.py",
    "tools/prepare_oac_dataset_card.py",
    "tests/test_publish_oac_hub.py",
    "docs/oac-v1-card-parent-2026-12-20.json",
    "docs/oac-v2-card-parent-2026-10-13.json",
    "docs/oac-v1-dataset-holo-adoption-2026-11-30.json",
    "tools/acquire_hf_publisher_token.py",
    "tests/test_acquire_hf_publisher_token.py",
    "tests/test_hf_org_token1_fallback.py",
    ".github/workflows/publish-oac-hub.yml",
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps_text(job: dict) -> str:
    return "\n".join(
        json.dumps(step.get("env", {}), sort_keys=True) + "\n" + str(step.get("run", ""))
        for step in job["steps"]
    )


def real_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
        )
    except OSError:
        pytest.skip("git is unavailable")
    if result.returncode:
        pytest.skip("not a git checkout")
    return result.stdout.strip()


# --- synthetic Git and Hub --------------------------------------------------


def package(profile: publisher.HubProfile, **overrides: bytes) -> dict[str, bytes]:
    files = {path: f"synthetic {profile.key} {path}\n".encode() for path in profile.files}
    files["README.md"] = CARD
    files.update(overrides)
    return files


def tree(profile: publisher.HubProfile, files: dict[str, bytes]) -> dict[str, bytes]:
    return {f"{profile.staged_dir}/{path}": raw for path, raw in files.items()}


class FakeGit:
    """Serves rev-parse, ls-tree and cat-file from in-memory trees."""

    def __init__(self, trees: dict[str, dict[str, bytes]], *, head: str = SOURCE,
                 modes: dict[str, str] | None = None) -> None:
        self.trees = trees
        self.head = head
        self.modes = modes or {}
        self.blobs: dict[str, bytes] = {}
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> bytes:
        self.calls.append(list(args))
        if args[:2] == ["rev-parse", "--verify"]:
            return (self.head + "\n").encode()
        if args[0] == "ls-tree":
            assert args[1:4] == ["-r", "-l", "-z"] and args[5] == "--"
            revision, prefix = args[4], args[6]
            out = b""
            for path, raw in sorted(self.trees.get(revision, {}).items()):
                if not path.startswith(prefix):
                    continue
                oid = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
                self.blobs[oid] = raw
                mode = self.modes.get(path, "100644")
                out += f"{mode} blob {oid} {len(raw):>7}\t{path}".encode() + b"\0"
            return out
        if args[:2] == ["cat-file", "blob"]:
            return self.blobs[args[2]]
        raise AssertionError(f"unexpected git call {args}")


class Missing(Exception):
    """Synthetic stand-in for huggingface_hub's RepositoryNotFoundError."""


class Operation:
    def __init__(self, *, path_in_repo: str, path_or_fileobj: bytes) -> None:
        self.path_in_repo = path_in_repo
        self.path_or_fileobj = path_or_fileobj
        self._is_committed = False


class FakeApi:
    """A one-repository Hub with immutable revisions and a parent-commit CAS."""

    def __init__(self, profile: publisher.HubProfile, files: dict[str, bytes] | None, *,
                 resolved_id: str | None = None, private: bool | None = False,
                 create_error: Exception | None = None, commit_lands: bool = True,
                 hidden: bool = False) -> None:
        self.profile = profile
        self.revisions: dict[str, dict[str, bytes]] = {}
        self.head: str | None = None
        if files is not None:
            self.revisions[PARENT] = {".gitattributes": b"*.bin filter=lfs\n", **files}
            self.head = PARENT
        self.resolved_id = resolved_id or profile.repo_id
        self.private = private
        self.create_error = create_error
        self.commit_lands = commit_lands
        self.hidden = hidden
        self.calls: list[tuple] = []
        self.commit_kwargs: dict | None = None
        self.after_commit = None

    def repo_info(self, repo_id, *, repo_type, revision):
        self.calls.append(("repo_info", repo_id, repo_type, revision))
        assert (repo_id, repo_type, revision) == (self.profile.repo_id, self.profile.repo_type, "main")
        if self.head is None or self.hidden:
            raise Missing(repo_id)
        return SimpleNamespace(id=self.resolved_id, private=self.private, sha=self.head)

    def list_repo_files(self, repo_id, *, repo_type, revision):
        self.calls.append(("list_repo_files", revision))
        return sorted(self.revisions[revision])

    def read_file(self, profile, path, revision):
        self.calls.append(("read", path, revision))
        return self.revisions[revision][path]

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, repo_type, private, exist_ok))
        if self.create_error is not None:
            raise self.create_error
        self.revisions[CREATED] = {".gitattributes": b"*.bin filter=lfs\n"}
        self.head = CREATED

    def create_commit(self, **kwargs):
        self.calls.append(("create_commit",))
        self.commit_kwargs = kwargs
        if kwargs["parent_commit"] != self.head:
            raise RuntimeError("synthetic 412: parent moved")
        files = dict(self.revisions[self.head])
        for operation in kwargs["operations"]:
            files[operation.path_in_repo] = operation.path_or_fileobj
            operation._is_committed = self.commit_lands
        self.revisions[NEW] = files
        self.head = NEW
        if self.after_commit is not None:
            self.after_commit(self)
        return SimpleNamespace(oid=NEW)

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]


def run(profile, api, *, publish, staged=None, fresh=None, git=None, grant=None,
        expected_parent=None, auth_api=None, write_card=None, write_dataset=None, preflight=False):
    staged = package(profile) if staged is None else staged
    git = git or FakeGit({SOURCE: tree(profile, staged)})
    fresh_calls: list[str] = []
    report = publisher.base_report(profile, SOURCE, publish)
    publisher.execute(
        profile, SOURCE, report,
        api=api, read_file=api.read_file, publish=publish, not_found=Missing,
        operation_factory=Operation, allow_create_grant=profile.allow_create if grant is None else grant,
        expected_parent=expected_parent, write_card=write_card, write_dataset=write_dataset,
        release_preflight=preflight,
        fresh_main=fresh or fresh_calls.append, git=git,
        auth_api=auth_api,
        auth_read_file=None if auth_api is None else auth_api.read_file,
    )
    return report, fresh_calls


def refused(profile, api, match, **kwargs):
    with pytest.raises(publisher.PublicationRefused, match=match):
        run(profile, api, **kwargs)
    assert "create_commit" not in api.names()


# --- registry and workflow binding -------------------------------------------


def test_registry_is_closed_and_matches_the_alignment_verifier() -> None:
    alignment = load_module(
        "oac_verify_hub_alignment", ROOT / "clinical-gateway" / "tools" / "verify_hub_alignment.py"
    )
    assert set(publisher.PROFILES) == {"oac-v1-model", "oac-v1-dataset", "oac-v2-model"}
    assert (MODEL.repo_id, MODEL.repo_type) == (alignment.MODEL_ID, "model")
    assert (DATASET.repo_id, DATASET.repo_type) == (alignment.DATASET_ID, "dataset")
    assert MODEL.files == alignment.MODEL_FILES
    assert DATASET.files == alignment.DATASET_FILES
    assert MODEL.staged_dir == "clinical-gateway/huggingface/model/oac-system-health-v1"
    assert DATASET.staged_dir == (
        "clinical-gateway/huggingface/dataset/oac-clinical-transport-observability-synthetic"
    )
    assert MODEL.replace_paths == {
        "README.md", "artifact_receipt.json", "oac_operational_health.py",
    }
    assert DATASET.replace_paths == frozenset({"dataset_receipt.json", "training_source_snapshot.py"})
    assert not MODEL.allow_create and not DATASET.allow_create
    assert MODEL.lock_group == "hf-write/model/SZLHOLDINGS/oac-system-health-v1"
    assert DATASET.lock_group == (
        "hf-write/dataset/SZLHOLDINGS/oac-clinical-transport-observability-synthetic"
    )
    assert (V2_MODEL.repo_id, V2_MODEL.repo_type) == (
        "SZLHOLDINGS/oac-ops-health-v2", "model"
    )
    assert V2_MODEL.staged_dir == "publishing/oac-ops-health-v2"
    assert V2_MODEL.files == {
        "LICENSE", "README.md", "artifact_receipt.json", "example_input.json",
        "model.json", "ops_health.py",
    }
    assert not V2_MODEL.allow_create and V2_MODEL.replace_paths == {"README.md"}
    assert V2_MODEL.lock_group == "hf-write/model/SZLHOLDINGS/oac-ops-health-v2"
    with pytest.raises(publisher.PublicationRefused, match="unknown OAC Hub profile"):
        publisher.resolve_profile("operator-chosen-target")


@pytest.mark.parametrize(
    "change",
    [
        {"replace_paths": frozenset({"extra.bin"})},
        {"repo_id": "someone-else/oac-system-health-v1"},
        {"repo_type": "space"},
        {"files": MODEL.files | {".gitattributes"}},
        {"key": "renamed"},
        {"allow_create": True},
    ],
)
def test_registry_check_refuses_inconsistent_profiles(change: dict) -> None:
    broken = dataclasses.replace(MODEL, **change)
    with pytest.raises(publisher.PublicationRefused, match="registry is inconsistent"):
        publisher._check_registry({MODEL.key: broken})


def test_workflow_binds_one_locked_publish_job_per_profile() -> None:
    jobs = workflow()["jobs"]
    publish_jobs = {name for name in jobs if name.startswith("publish-")}
    assert publish_jobs == {profile.job_id for profile in publisher.PROFILES.values()}
    for profile in publisher.PROFILES.values():
        job = jobs[profile.job_id]
        assert job["needs"] == ["verify"]
        assert job["concurrency"] == {"group": profile.lock_group, "cancel-in-progress": False}
        expected_if = V2_PUBLISH_IF if profile is V2_MODEL else PUBLISH_IF
        assert " ".join(job["if"].split()) == expected_if
        text = steps_text(job)
        assert f"--profile {profile.key}" in text
        assert f"--target-repo {profile.repo_id}" in text
        assert f"--target-type {profile.repo_type}" in text
        assert f"--report reports/{profile.key}-publication.json" in text
        assert f'"PROFILE": "{profile.key}"' in text
        assert f'"TARGET_REPO": "{profile.repo_id}"' in text
        assert f'"TARGET_TYPE": "{profile.repo_type}"' in text
        assert ("--expect-reviewed-dataset" in text) is (profile is DATASET)
        assert "--publish" in text
        assert ("--allow-create" in text) is profile.allow_create
        assert "--oidc-resource" not in text
        assert "This publication run no longer owns current protected main." in text
        checkout = job["steps"][1]
        assert checkout["with"]["ref"] == "${{ github.sha }}"
        assert checkout["with"]["persist-credentials"] is False


def test_workflow_permissions_triggers_and_main_only_dispatch() -> None:
    data = workflow()
    triggers = data.get("on", data.get(True))
    assert data["permissions"] == {"contents": "read"}
    assert data["jobs"]["verify"]["permissions"] == {"contents": "read", "attestations": "read"}
    assert all("permissions" not in job for key, job in data["jobs"].items() if key != "verify")
    assert "id-token" not in WORKFLOW.read_text(encoding="utf-8")
    assert triggers["pull_request"] == {"branches": ["main"], "paths": WATCHED_PATHS}
    # Publishing is dispatch-only: push runs failed closed on the parent-commit
    # CAS whenever main moved during the run, carry no regression signal.
    assert "push" not in triggers
    dispatch = triggers["workflow_dispatch"]["inputs"]
    assert set(dispatch) == {"publish"}
    assert dispatch["publish"]["type"] == "boolean"
    assert dispatch["publish"]["required"] is True
    assert dispatch["publish"]["default"] is False


def test_only_publish_jobs_see_credentials_or_publish() -> None:
    jobs = workflow()["jobs"]
    for name, job in jobs.items():
        dumped = yaml.safe_dump(job)
        if name == "verify":
            # Only a protected, read-only main dispatch may receive the v1 reader.
            assert dumped.count("secrets.") == 1
            assert "secrets.HUGGING_FACE_HUB_TOKEN" not in dumped
            dry = next(step for step in job["steps"] if step.get("name") == "Dry-run every closed profile against the Hub")
            assert dry["env"]["OAC_V1_READ_TOKEN"] == (
                "${{ github.repository == 'szl-holdings/szl-forge' && github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.ref_protected && !inputs.publish && secrets.OAC_V1_READ_TOKEN || '' }}"
            )
            assert dry["env"]["RELEASE_PREFLIGHT"] == (
                "${{ github.event_name == 'workflow_dispatch' && inputs.publish }}"
            )
            assert 'elif [ "${RELEASE_PREFLIGHT}" = true ]; then' in dry["run"]
            assert 'expect=(--release-preflight)' in dry["run"]
            assert 'elif [ "${RELEASE_PREFLIGHT}" = false ]; then' in dry["run"]
            assert 'expect=(--expect-delta-since "${SOURCE_REVISION}")' in dry["run"]
            assert "exit 0" not in dry["run"]
            assert 'if ! HF_READONLY_TOKEN="${reader}" python tools/publish_oac_hub.py' in dry["run"]
            assert dry["run"].index("failed=0") < dry["run"].index("for profile in")
            assert dry["run"].index("failed=1") < dry["run"].index("done")
            assert dry["run"].rstrip().endswith('exit "${failed}"')
            upload = next(step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/upload-artifact"))
            assert upload["with"]["if-no-files-found"] == "error"
            assert upload["with"]["path"] == "reports/*-dry-run.json"
        elif not name.startswith("publish-"):
            assert "secrets." not in dumped
            assert "--publish" not in steps_text(job)
    verify = jobs["verify"]
    assert verify["if"] == (
        "${{ github.event_name == 'pull_request' || "
        "(github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main') }}"
    )
    text = steps_text(verify)
    for profile in publisher.PROFILES.values():
        assert profile.key in text
    assert '--expect-delta-since "${BASE_REVISION}"' in text
    alignment = jobs["alignment"]
    assert set(alignment["needs"]) == {MODEL.job_id, DATASET.job_id}
    assert " ".join(alignment["if"].split()) == PUBLISH_IF
    assert "clinical-gateway/tools/verify_hub_alignment.py" in steps_text(alignment)
    v2_alignment = jobs["alignment-v2"]
    assert v2_alignment["needs"] == [V2_MODEL.job_id]
    assert " ".join(v2_alignment["if"].split()) == V2_PUBLISH_IF
    assert "--profile oac-v2-model" in steps_text(v2_alignment)
    assert '--expect-parent "${MODEL_REVISION}"' in steps_text(v2_alignment)
    assert 'report["state"] != "NO_CHANGE"' in steps_text(v2_alignment)


@pytest.mark.skipif(sys.platform == "win32", reason="The verification step runs on Ubuntu")
@pytest.mark.parametrize(("event", "release", "reader", "fail_v1"), [
    ("pull_request", "false", False, False),
    ("workflow_dispatch", "true", False, False),
    ("workflow_dispatch", "false", False, True),
    ("workflow_dispatch", "false", True, False),
    ("workflow_dispatch", "false", True, True),
])
def test_reader_isolated_to_manual_private_v1_check(event, release, reader, fail_v1):
    """Execute the workflow's shell with inert git and publisher functions."""
    steps = workflow()["jobs"]["verify"]["steps"]
    script = next(s["run"] for s in steps if s.get("name") == "Dry-run every closed profile against the Hub")
    # A synthetic input even on the excluded event paths tests the shell guard
    # independently of the GitHub expression checked above.
    stubs = r"""
git() {
    [[ -z "${OAC_V1_READ_TOKEN:-}" && -z "${HF_READONLY_TOKEN:-}" ]] || exit 41
    if [[ "$1" == rev-parse ]]; then printf '%s\n' "$SOURCE_REVISION"; fi
}
python() {
    [[ "$1" == tools/publish_oac_hub.py && "$2" == --profile ]] || exit 42
    [[ -z "${OAC_V1_READ_TOKEN:-}" ]] || exit 43
    local access=anonymous
    if [[ -n "${HF_READONLY_TOKEN:-}" ]]; then
        [[ "${HF_READONLY_TOKEN:-}" == fixture-only ]] || exit 44
        access=reader
    fi
    printf '%s %s\n' "$3" "$access"
    if [[ "$3" == oac-v1-model && "$FAIL_V1" == yes ]]; then return 1; fi
}
"""
    env = {"EVENT_NAME": event, "SOURCE_REVISION": SOURCE, "BASE_REVISION": BASE,
           "RELEASE_PREFLIGHT": release, "FAIL_V1": "yes" if fail_v1 else "no",
           "OAC_V1_READ_TOKEN": "fixture-only" if reader or event == "pull_request" or release == "true" else "",
           "HF_READONLY_TOKEN": "unexpected-inherited-value"}
    run = subprocess.run(["bash", "--noprofile", "--norc", "-c", stubs + script],
                         env=env, text=True, capture_output=True, timeout=10)
    assert run.returncode == int(fail_v1), run.stderr
    assert run.stdout.splitlines() == [
        "oac-v1-model " + ("reader" if reader else "anonymous"),
        "oac-v1-dataset anonymous", "oac-v2-model anonymous",
    ]


def test_v2_staged_bytes_and_card_bind_the_protected_research_merge() -> None:
    staged = ROOT / V2_MODEL.staged_dir
    source = ROOT / "ops-health" / "v2" / "ops-health"
    expected_hashes = {
        "LICENSE": "145a78cf10c6cfd87e99b94dd7ede2839a9103ba2293e287ed5fdc1674f81ac6",
        "ops_health.py": "b0a64ff3f26ea284b0588de351ed7795a6089203b35fded0e7d82cbd4871aed9",
        "model.json": "b830a5edca271d667ab09b378dd5d3ab505d71a7e3451de8d9ca2bacfeed977c",
        "artifact_receipt.json": "442486a3b451f0ad765aac253830cdc5455bad3a34186b4cf73388cf207056f2",
        "example_input.json": "afa7c8e5081c682877ad489259592951f854ba2558d409fdcf071ba845d4fb63",
    }
    for name, expected in expected_hashes.items():
        raw = (staged / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        if name != "LICENSE":
            assert raw == (source / name).read_bytes()
    card = (staged / "README.md").read_text(encoding="utf-8")
    assert "56a00821858825f529c40c7322c2f1584608d6e5" in card
    assert "SYNTHETIC" in card.upper()
    assert "unpublished" in card.lower()
    assert "proposal-only" in card.lower()
    # The card names no health-care use at all; its boundary is stated generically.
    assert "clinical" not in card.lower()
    assert "not a health-care" in card.lower()
    assert "every authority flag is false" in card.lower()
    assert "unsigned receipt" in card.lower()
    assert "does not authenticate that origin" in card.lower()


def test_every_publish_job_holds_its_canonical_lock() -> None:
    # The LOCKED_WRITERS registration (HF upgrade plan D3) follows with a
    # Foundation-coordinated change, because tests/test_hf_write_locks.py is in
    # foundation-runtime.yml's push path filter. Until then the lock is asserted
    # here, and any registration that does exist must agree with it.
    jobs = workflow()["jobs"]
    locks = load_module("oac_hf_write_locks", ROOT / "tests" / "test_hf_write_locks.py")
    for profile in publisher.PROFILES.values():
        concurrency = jobs[profile.job_id]["concurrency"]
        assert concurrency["group"] == profile.lock_group
        assert concurrency["cancel-in-progress"] is False
        registered = locks.LOCKED_WRITERS.get(("publish-oac-hub.yml", profile.job_id))
        assert registered in (None, profile.lock_group)


# --- Git source ---------------------------------------------------------------


def test_staged_packages_at_head_are_the_closed_file_sets() -> None:
    head = real_head()
    for profile in publisher.PROFILES.values():
        files = publisher.staged_package(profile, head)
        assert set(files) == set(profile.files)
        assert all(files.values())
        if profile.key == "oac-v1-dataset":
            assert publisher.sha256_bytes(files["README.md"]) == (
                "ede54ce992512f598fd6501d7341325b61b808db651b3dee816dd163553d6cf4"
            )
        else:
            assert b"\r" not in files["README.md"]


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda files: files.pop("model.json"), "file set drifted"),
        (lambda files: files.update({"extra.py": b"x\n"}), "file set drifted"),
        (lambda files: files.update({"README.md": CARD.replace(b"\n", b"\r\n")}), "LF line endings"),
        (lambda files: files.update({"README.md": b"# no front matter\n"}), "front matter is missing"),
        (lambda files: files.update({"README.md": b"---\nlicense: x\n"}), "not closed"),
        (lambda files: files.update({"README.md": b"---\n- a\n---\n"}), "must be a mapping"),
        (lambda files: files.update({"README.md": b"---\n\xff\n---\n"}), "UTF-8"),
        (lambda files: files.update({"model.json": b"x" * (publisher.MAX_FILE_BYTES + 1)}), "bounded"),
    ],
)
def test_staged_package_refuses_drift_and_unsafe_cards(mutate, match) -> None:
    files = package(MODEL)
    mutate(files)
    git = FakeGit({SOURCE: tree(MODEL, files)})
    with pytest.raises(publisher.PublicationRefused, match=match):
        publisher.staged_package(MODEL, SOURCE, git=git)


@pytest.mark.parametrize("mode", ["100755", "120000"])
def test_staged_package_refuses_executable_or_symlink_entries(mode: str) -> None:
    files = package(MODEL)
    path = f"{MODEL.staged_dir}/model.json"
    git = FakeGit({SOURCE: tree(MODEL, files)}, modes={path: mode})
    with pytest.raises(publisher.PublicationRefused, match="regular non-executable blob"):
        publisher.staged_package(MODEL, SOURCE, git=git)


def test_staged_change_since_names_exactly_the_changed_paths() -> None:
    old, new = package(MODEL), package(MODEL, **{"README.md": NEW_CARD})
    git = FakeGit({BASE: tree(MODEL, old), SOURCE: tree(MODEL, new)})
    assert publisher.staged_change_since(MODEL, BASE, SOURCE, git=git) == ["README.md"]
    git = FakeGit({BASE: tree(MODEL, new), SOURCE: tree(MODEL, new)})
    assert publisher.staged_change_since(MODEL, BASE, SOURCE, git=git) == []
    git = FakeGit({BASE: {}, SOURCE: tree(MODEL, new)})
    assert publisher.staged_change_since(MODEL, BASE, SOURCE, git=git) == sorted(MODEL.files)


# --- dry-run expectations against the pull request base ------------------------

HAND_EDIT = b"---\nlicense: apache-2.0\n---\n\n# Synthetic card, edited on the Hub\n"
WIDE = dataclasses.replace(MODEL, replace_paths=MODEL.files)


def dry_run_since(profile, *, base: dict, head: dict, hub: dict):
    git = FakeGit({BASE: tree(profile, base), SOURCE: tree(profile, head)})
    api = FakeApi(profile, hub)
    report, _ = run(profile, api, publish=False, staged=head, git=git)
    return report, git, api


def test_expected_delta_holds_when_the_hub_sits_at_the_base() -> None:
    base, head = package(MODEL), package(MODEL, **{"README.md": NEW_CARD})
    report, git, api = dry_run_since(MODEL, base=base, head=head, hub=base)
    publisher.assert_expected_delta(MODEL, BASE, SOURCE, report, git=git)
    assert report["expected_delta_since"] == {
        "base_revision": BASE,
        "parent_revision": PARENT,
        "hub_equals_base": True,
        "hub_drift": [],
        "delta": ["README.md"],
    }
    assert "create_commit" not in api.names()


def test_expected_delta_refuses_a_hub_that_drifted_from_the_base() -> None:
    # The path lists agree, so only the byte comparison can see the drift.
    base, head = package(MODEL), package(MODEL, **{"README.md": NEW_CARD})
    hub = package(MODEL, **{"README.md": HAND_EDIT})
    report, git, _ = dry_run_since(MODEL, base=base, head=head, hub=hub)
    assert report["delta"] == publisher.staged_change_since(MODEL, BASE, SOURCE, git=git)
    with pytest.raises(publisher.PublicationRefused, match="base revision's staged bytes: README.md"):
        publisher.assert_expected_delta(MODEL, BASE, SOURCE, report, git=git)
    assert report["expected_delta_since"]["hub_equals_base"] is False
    assert report["expected_delta_since"]["hub_drift"] == ["README.md"]


def test_v2_owner_classification_is_metadata_and_disclosures_remain_visible():
    card = (ROOT / V2_MODEL.staged_dir / "README.md").read_text(encoding="utf-8")
    _, header, body = card.split("---\n", 2)
    tags = yaml.safe_load(header)["tags"]
    assert tags.count("szl-kind:card-only") == 1
    assert tags.count("szl-audit:2026-12-21") == 1
    # These lines must appear in the visible body before any HTML comments.
    visible = body.split("<!-- SZL-NATIVE-PRESENTATION", 1)[0].splitlines()
    assert sum(line.startswith("> **What this repository is (audited 2026-12-21).**") for line in visible) == 1
    assert sum(line.startswith("> DISCLAIMER (LAP282, estate policy):") for line in visible) == 1


def v2_transition(*, remove_notice=False, alter_artifact=False):
    notice = b"> DISCLAIMER (LAP282, estate policy): Keep this."
    prior = package(V2_MODEL, **{"README.md": NEW_CARD})
    live = package(V2_MODEL, **{"README.md": CARD + b"\r\n" + notice + b"\r\n"})
    candidate = dict(prior)
    candidate["README.md"] = NEW_CARD + b"\n# Revised\n"
    if not remove_notice:
        candidate["README.md"] += notice + b"\n"
    if alter_artifact:
        # Leave Hub and candidate equal so the earlier path filter cannot
        # mask drift in the prior protected tree.
        prior["LICENSE"] += b"drift\n"
    report, git, api = dry_run_since(V2_MODEL, base=prior, head=candidate, hub=live)
    approval = {
        "schema": "szl.oac-v2-reviewed-card-parent/v1", "profile": V2_MODEL.key,
        "target": V2_MODEL.repo_id, "permitted_delta": ["README.md"],
        "source_revision": SOURCE, "reviewed_parent": PARENT,
        "prior_source_card": dict(revision=BASE, **publisher.evidence_for(prior)["README.md"]),
        "live_inventory": report["hub_files"],
        "files": [dict(kind=kind, revision=revision, path=path, **item)
                  for kind, revision, data in (("live", PARENT, live), ("source", SOURCE, candidate))
                  for path, item in publisher.evidence_for(data).items()],
    }
    return report, git, api, approval


def test_exact_public_v2_transition_is_read_only_and_keeps_the_hub_difference():
    report, git, api, approval = v2_transition()
    publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    delta = report["expected_delta_since"]
    assert delta["hub_equals_base"] is False
    assert delta["hub_drift"] == delta["delta"] == ["README.md"]
    assert delta["reviewed_reconciliation"]["state"] == "EXACT_V2_CARD_TRANSITION_VERIFIED"
    assert report["owner_notices_removed"] is False
    assert not {"create_commit", "create_repo"} & set(api.names())


@pytest.mark.parametrize("fault", [
    "lost_notice", "unchecked_notices", "artifact", "prior", "candidate", "parent",
    "lookup", "private", "redirect", "inventory", "write", "live",
])
def test_v2_transition_refuses_unverified_inputs(fault):
    report, git, api, approval = v2_transition(
        remove_notice=fault == "lost_notice", alter_artifact=fault == "artifact"
    )
    if fault == "unchecked_notices": report.pop("owner_notices_removed")
    if fault == "prior": approval["prior_source_card"]["sha256"] = "0" * 64
    if fault == "candidate": report["staged"]["README.md"]["sha256"] = "0" * 64
    if fault == "parent": approval["reviewed_parent"] = NEW
    if fault == "lookup": report["lookup"] = "authenticated-fallback"
    if fault == "private": report["target_observation"] = "PRIVATE_ATTESTED"
    if fault == "redirect": report["resolved_repo_id"] = MODEL.repo_id
    if fault == "inventory": report["hub_files"] = report["hub_files"] + ["extra"]
    if fault == "write": report["mode"] = "publish"
    if fault == "live": report["hub_before"]["README.md"]["sha256"] = "0" * 64
    with pytest.raises(publisher.PublicationRefused):
        publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    assert not {"create_commit", "create_repo"} & set(api.names())


def reconciliation_fixture():
    accepted = package(V2_MODEL, **{"README.md": NEW_CARD})
    live = package(V2_MODEL)
    report, git, api = dry_run_since(V2_MODEL, base=accepted, head=accepted, hub=live)
    approval = {
        "schema": "szl.oac-v2-reviewed-card-parent/v1", "profile": V2_MODEL.key,
        "target": V2_MODEL.repo_id, "permitted_delta": ["README.md"],
        "source_revision": BASE, "reviewed_parent": PARENT,
        "live_inventory": report["hub_files"],
        "files": [dict(kind=kind, revision=revision, path=path, **evidence)
                  for kind, revision, data in (("live", PARENT, live), ("source", BASE, accepted))
                  for path, evidence in publisher.evidence_for(data).items()],
    }
    return report, git, api, approval


def test_reviewed_reconciliation_proves_prior_accepted_card_without_claiming_base_parity():
    report, git, api, approval = reconciliation_fixture()
    publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    evidence = report["expected_delta_since"]
    assert evidence["hub_equals_base"] is False
    assert evidence["delta"] == []
    assert evidence["reviewed_reconciliation"]["delta"] == ["README.md"]
    assert "create_commit" not in api.names()


@pytest.mark.parametrize("mutation", ["parent", "live_hash", "source_hash", "missing", "duplicate", "extra_inventory", "target", "publish"])
def test_reviewed_reconciliation_refuses_any_bound_evidence_drift(mutation):
    report, git, _, approval = reconciliation_fixture()
    if mutation == "parent": approval["reviewed_parent"] = NEW
    elif mutation == "live_hash": approval["files"][0]["sha256"] = "0" * 64
    elif mutation == "source_hash": approval["files"][-1]["sha256"] = "0" * 64
    elif mutation == "missing": approval["files"].pop()
    elif mutation == "duplicate": approval["files"].append(approval["files"][0])
    elif mutation == "extra_inventory": approval["live_inventory"] = approval["live_inventory"] + ["unexpected"]
    elif mutation == "target": approval["target"] = "another/repo"
    elif mutation == "publish": report["mode"] = "publish"
    with pytest.raises(publisher.PublicationRefused):
        publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)


def test_reviewed_reconciliation_refuses_new_candidate_package_changes():
    report, _, _, approval = reconciliation_fixture()
    accepted = package(V2_MODEL, **{"README.md": NEW_CARD})
    candidate = package(V2_MODEL, **{"README.md": HAND_EDIT})
    report, git, _ = dry_run_since(V2_MODEL, base=accepted, head=candidate, hub=package(V2_MODEL))
    with pytest.raises(publisher.PublicationRefused, match="outside its closed scope"):
        publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)


@pytest.mark.parametrize(("profile", "path"), [
    (MODEL, "docs/oac-v1-card-parent-2026-12-20.json"),
    (V2_MODEL, "docs/oac-v2-card-parent-2026-10-13.json"),
])
def test_card_writer_and_verifier_share_one_digest_pinned_parent(profile, path):
    jobs = workflow()["jobs"]
    writer = steps_text(jobs[profile.job_id])
    assert writer.count("--expect-reviewed-card ") == 1
    assert f"--expect-reviewed-card {path}" in writer
    assert "--expect-parent" not in writer
    assert f"--reviewed-parent-approval {path}" in steps_text(jobs["verify"])
    approval = publisher.parse_reviewed_card_approval((ROOT / path).read_bytes())
    assert approval["profile"] == profile.key
    assert approval["target"] == profile.repo_id
    assert approval["permitted_delta"] == ["README.md"]
    assert approval["reviewed_parent"] != approval["previous_expected_parent"]
    expected = {row["path"]: {"bytes": row["bytes"], "sha256": row["sha256"]}
                for row in approval["files"] if row["kind"] == "source"}
    staged = publisher.staged_package(profile, real_head())
    assert publisher.evidence_for(staged) == expected
    live = {row["path"]: {"bytes": row["bytes"], "sha256": row["sha256"]}
            for row in approval["files"] if row["kind"] == "live"}
    assert live.keys() == expected.keys()
    assert sorted(k for k in expected if expected[k] != live[k]) == ["README.md"]


def test_card_writer_compares_exact_bytes_before_using_parent():
    _, _, api, approval = reconciliation_fixture()
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    report, _ = run(V2_MODEL, api, publish=True, staged=staged, write_card=approval)
    assert report["state"] == "PUBLISHED"
    assert api.commit_kwargs["parent_commit"] == approval["reviewed_parent"]
    assert [op.path_in_repo for op in api.commit_kwargs["operations"]] == ["README.md"]


@pytest.mark.parametrize("change", [
    "private", "unresolved", "parent", "target", "scope", "inventory",
    "live_card", "staged_card", "second_pin", "dry_run",
])
def test_card_writer_refuses_drift_before_any_effect(change):
    _, _, api, approval = reconciliation_fixture()
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    if change == "private":
        api.private = True
    elif change == "unresolved":
        api.hidden = True
    elif change == "parent":
        approval["reviewed_parent"] = NEW
    elif change == "target":
        approval["target"] = MODEL.repo_id
    elif change == "scope":
        approval["permitted_delta"].append("model.json")
    elif change == "inventory":
        api.revisions[PARENT]["extra.txt"] = b"unexpected"
    elif change == "live_card":
        api.revisions[PARENT]["README.md"] = HAND_EDIT
    elif change == "staged_card":
        staged["README.md"] = HAND_EDIT
    with pytest.raises(publisher.PublicationRefused):
        run(V2_MODEL, api, publish=change != "dry_run", staged=staged,
            expected_parent=PARENT if change == "second_pin" else None, write_card=approval)
    assert "create_commit" not in api.names() and "create_repo" not in api.names()


def test_cli_card_writer_fetches_the_pin_from_the_git_revision(monkeypatch, tmp_path):
    head = real_head()
    api = FakeApi(V2_MODEL, publisher.staged_package(V2_MODEL, head))
    fake_clients(monkeypatch, api)
    monkeypatch.setattr(publisher, "assert_current_main", lambda _: None)
    output = tmp_path / "card-pin.json"
    path = "docs/oac-v2-card-parent-2026-10-13.json"
    code = publisher.main([
        "--profile", V2_MODEL.key, "--source-revision", head, "--publish",
        "--expect-reviewed-card", path, "--report", str(output),
    ], environ=CI)
    report = json.loads(output.read_text(encoding="utf-8"))
    approval = publisher.parse_reviewed_card_approval((ROOT / path).read_bytes())
    assert code == 1 and report["state"] == "REFUSED"
    assert report["expected_parent"] == {
        "revision": approval["reviewed_parent"], "observed": PARENT, "matches": False,
    }
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


def prior_dataset_card(fixed: bytes) -> bytes:
    header = b"---\ntags:\n  - szl-kind:evidence\n---\n\n"
    return header + fixed.replace(b"  - szl-kind:evidence\r\n", b"", 1)


def test_dataset_card_matches_reviewed_repair_and_preserves_original_body():
    from tools.prepare_oac_dataset_card import prepare

    staged = publisher.staged_package(DATASET, real_head())
    fixed = staged["README.md"]
    raw = prior_dataset_card(fixed)
    assert publisher.sha256_bytes(raw) == "2e1de5e9a1f3160053c6a772d3233339825f2c8fb323b371fa40d4b9fb9915c8"
    assert prepare(raw) == prepare(fixed) == fixed
    for altered in (raw + b" ", fixed + b" "):
        with pytest.raises(ValueError, match="changed"):
            prepare(altered)
    header, body = fixed.replace(b"\r\n", b"\n")[4:].split(b"\n---\n", 1)
    metadata = yaml.safe_load(header)
    assert metadata["license"] == "apache-2.0"
    assert {"synthetic", "transport-health", "szl-kind:evidence"} <= set(metadata["tags"])
    assert metadata["tags"].count("szl-kind:evidence") == 1
    assert [x["split"] for x in metadata["configs"][0]["data_files"]] == [
        "train", "validation", "test",
    ]
    assert not body.lstrip().startswith(b"---\n")
    assert raw.replace(b"\r\n", b"\n").endswith(body)
    previous = {**staged, "README.md": raw}
    with pytest.raises(publisher.PublicationRefused, match="outside replace_paths"):
        publisher.plan_delta(DATASET, staged, previous)
    refused(DATASET, FakeApi(DATASET, previous), "multiple metadata headers",
            publish=True, staged=previous)


def test_dataset_readback_binds_card_parent_inventory_and_all_source_bytes():
    receipt = (ROOT / "docs/oac-v1-dataset-holo-adoption-2026-11-30.json").read_bytes()
    approval = publisher.parse_reviewed_adoption_approval(receipt)
    with pytest.raises(publisher.PublicationRefused, match="reviewed digest"):
        publisher.parse_reviewed_adoption_approval(receipt + b" ")
    staged = publisher.staged_package(DATASET, real_head())
    previous = {**staged, "README.md": prior_dataset_card(staged["README.md"])}
    git = FakeGit({BASE: tree(DATASET, previous), SOURCE: tree(DATASET, staged)})
    api = FakeApi(DATASET, staged)
    api.head = approval["reviewed_parent"]
    api.revisions[api.head] = api.revisions.pop(PARENT)
    report, _ = run(DATASET, api, publish=False, staged=staged, git=git)
    assert report["state"] == "NO_CHANGE" and report["delta"] == []
    assert report["multiple_metadata_headers"] is False
    publisher.assert_dataset_release(DATASET, report, approval)

    def verify(snapshot):
        publisher.assert_expected_delta(
            DATASET, BASE, SOURCE, snapshot, git=git, reviewed_parent=approval,
        )

    verify(report)
    evidence = report["expected_delta_since"]
    assert evidence["hub_equals_base"] is False
    assert evidence["hub_drift"] == evidence["delta"] == ["README.md"]
    assert evidence["reviewed_reconciliation"]["adopted_paths"] == ["README.md"]
    changed = {"bytes": 1, "sha256": "0" * 64}
    for override in (
        {"parent_revision": PARENT},
        {"hub_files": report["hub_files"] + ["extra"]},
        {"hub_before": {**report["hub_before"], "LICENSE": changed}},
        {"staged": {**report["staged"], "README.md": changed}},
        {"staged": {**report["staged"], "dataset_receipt.json": changed}},
    ):
        with pytest.raises(publisher.PublicationRefused):
            verify({**report, **override})
    assert not {"create_repo", "create_commit"} & set(api.names())


@pytest.mark.parametrize("change", ["base_card", "staged_card", "inventory", "kernel", "unsigned",
                                      "two_paths", "profile", "write", "prior", None])
def test_v1_transition_binds_live_base_and_staged_independently(change):
    raw = (ROOT / "docs/oac-v1-card-parent-2026-12-20.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    staged = publisher.evidence_for(publisher.staged_package(MODEL, real_head()))
    prior = approval["prior_source_card"]
    base = {**staged, "README.md": {"bytes": prior["bytes"], "sha256": prior["sha256"]}}
    profile = MODEL
    paths = ["README.md"]
    report = {
        "lookup": "protected-main-attestation", "target_observation": "PRIVATE_ATTESTED",
        "mode": "dry_run", "staged": staged, "parent_revision": approval["reviewed_parent"],
        "hub_before": {row["path"]: {"bytes": row["bytes"], "sha256": row["sha256"]}
                       for row in approval["files"] if row["kind"] == "live"},
        "hub_files": sorted(approval["live_inventory"]), "delta": ["README.md"],
        "expected_delta_since": {"hub_equals_base": False},
    }
    if change == "base_card":
        base["README.md"] = staged["README.md"]
    elif change == "staged_card":
        staged["README.md"] = report["hub_before"]["README.md"]
    elif change == "inventory":
        report["hub_files"].append("extra")
    elif change == "kernel":
        staged["oac_operational_health.py"] = {"bytes": 7, "sha256": "0" * 64}
    elif change == "unsigned":
        report["lookup"] = "anonymous"
    elif change == "two_paths":
        paths.append("model.json")
    elif change == "profile":
        profile = V2_MODEL
    elif change == "write":
        report["mode"] = "publish"
    elif change == "prior":
        approval.pop("prior_source_card")
    if change is not None:
        with pytest.raises(publisher.PublicationRefused):
            publisher.assert_reviewed_card_reconciliation(profile, base, paths, report, approval)
    else:
        publisher.assert_reviewed_card_reconciliation(profile, base, paths, report, approval)
        comparison = report["expected_delta_since"]
        assert comparison["hub_equals_base"] is False
        assert comparison["reviewed_reconciliation"]["state"] == "EXACT_V1_CARD_TRANSITION_VERIFIED"


def observation_context():
    return {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_REPOSITORY": publisher.SOURCE_REPOSITORY,
            "OAC_PULL_NUMBER": "931", "GITHUB_REF": "refs/pull/931/merge", "GITHUB_BASE_REF": "main",
            "SOURCE_REVISION": SOURCE, "BASE_REVISION": BASE}


def test_protected_observation_still_requires_full_byte_comparison(monkeypatch):
    raw = (ROOT / "docs/oac-v1-card-parent-2026-12-20.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    staged = publisher.staged_package(MODEL, real_head())
    seen = []
    monkeypatch.setattr(publisher.time, "time", lambda: 9001)

    def verified(subject, base):
        seen.append(json.loads(subject))
        return base == BASE

    monkeypatch.setattr(publisher, "verify_observation", verified)
    report = publisher.base_report(MODEL, SOURCE, False)
    api = FakeApi(MODEL, None)
    git = FakeGit({SOURCE: tree(MODEL, staged), BASE: tree(MODEL, staged)})
    publisher.execute(MODEL, SOURCE, report, api=api, read_file=api.read_file, publish=False,
                      not_found=Missing, operation_factory=Operation, git=git,
                      observation=(BASE, approval, observation_context()))
    assert seen == [["szl.oac-private-observation/v1", "szl-holdings/szl-forge", "931",
                     SOURCE, BASE, "44d5058359ac01fb220192bcf44f6f4d684d14086a966ff95f94a5e6176b4d2c", 30]]
    assert report["lookup"] == "protected-main-attestation"
    assert report["target_observation"] == "PRIVATE_ATTESTED"
    publisher.assert_expected_delta(MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    assert report["expected_delta_since"]["hub_equals_base"] is False
    assert report["delta"] == ["README.md"]
    report["staged"]["model.json"]["sha256"] = "0" * 64
    with pytest.raises(publisher.PublicationRefused):
        publisher.assert_expected_delta(MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    assert api.names() == ["repo_info"]


@pytest.mark.parametrize("fault", ["wrong_base", "wrong_head", "wrong_ref", "wrong_event",
                                   "unsigned", "expired", "publish", "profile", "inventory"])
def test_private_observation_rejects_mismatched_or_stale_context(monkeypatch, fault):
    raw = (ROOT / "docs/oac-v1-card-parent-2026-12-20.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    env = observation_context()
    if fault == "wrong_head":
        env["SOURCE_REVISION"] = NEW
    if fault == "wrong_base":
        env["BASE_REVISION"] = NEW
    if fault == "wrong_ref":
        env["GITHUB_REF"] = "refs/pull/910/merge"
    if fault == "wrong_event":
        env["GITHUB_EVENT_NAME"] = "workflow_dispatch"
    if fault == "inventory":
        approval["live_inventory"].append("unknown")
    monkeypatch.setattr(publisher.time, "time", lambda: 9001)
    monkeypatch.setattr(publisher, "verify_observation",
                        lambda subject, _: json.loads(subject)[-1] == 28 if fault == "expired" else fault != "unsigned")
    profile = V2_MODEL if fault == "profile" else MODEL
    report = publisher.base_report(profile, SOURCE, fault == "publish")
    report["staged"] = publisher.evidence_for(package(profile))
    with pytest.raises(publisher.PublicationRefused):
        publisher.private_observation(profile, SOURCE, BASE, report, approval, env)


@pytest.mark.parametrize(("returncode", "output", "accepted"), [
    (1, b"[{}]", False), (0, b"[]", False), (0, b"invalid", False), (0, b"[{}]", False), (0, None, True),
])
def test_observation_verifier_pins_workflow_source_issuer_and_predicate(
        monkeypatch, returncode, output, accepted):
    def run(args, **kwargs):
        assert args[:3] == ["gh", "attestation", "verify"]
        assert Path(args[3]).read_bytes() == b"subject"
        assert args[args.index("--cert-identity") + 1] == (
            "https://github.com/szl-holdings/szl-forge/.github/workflows/"
            "oac-private-observation.yml@refs/heads/main"
        )
        assert args[args.index("--source-ref") + 1] == "refs/heads/main"
        assert args[args.index("--source-digest") + 1] == BASE
        assert args[args.index("--signer-digest") + 1] == BASE
        assert args[args.index("--cert-oidc-issuer") + 1] == "https://token.actions.githubusercontent.com"
        assert args[args.index("--predicate-type") + 1].endswith("/oac/private-observation/v1")
        assert "--deny-self-hosted-runners" in args
        valid = {"verificationResult": {"verifiedTimestamps": [{"witness": "fixture"}], "statement": {
            "predicateType": args[args.index("--predicate-type") + 1],
            "predicate": {"scope": "private-v1-byte-observation-only", "publication_authorized": False},
            "subject": [{"digest": {"sha256": publisher.sha256_bytes(b"subject")}}],
        }}}
        return SimpleNamespace(returncode=returncode, stdout=output if output is not None else json.dumps([valid]))

    monkeypatch.setattr(publisher.subprocess, "run", run)
    assert publisher.verify_observation(b"subject", BASE) is accepted


def test_preflight_proves_the_card_without_requesting_write_operations():
    _, _, _, approval = reconciliation_fixture()
    api = FakeApi(V2_MODEL, package(V2_MODEL))
    accepted = package(V2_MODEL, **{"README.md": NEW_CARD})
    report, fresh = run(V2_MODEL, api, publish=False, staged=accepted,
                        write_card=approval, preflight=True)
    assert report["state"] == "DELTA" and report["head_after"] == PARENT
    assert report["release_preflight"] and report["delta"] == ["README.md"]
    assert fresh == [SOURCE] and api.names().count("repo_info") == 2
    assert not {"create_commit", "create_repo"} & set(api.names())


@pytest.mark.parametrize("fault", ["race", "no_approval", "fallback", "private", "staged", "publish"])
def test_preflight_cannot_authorize_a_partial_release(fault):
    _, _, api, approval = reconciliation_fixture()
    accepted = package(V2_MODEL, **{"README.md": NEW_CARD})
    if fault == "race":
        read = api.read_file

        def move(profile, path, revision):
            data = read(profile, path, revision)
            api.head = NEW
            return data

        api.read_file = move
    elif fault == "private":
        api.private = True
    elif fault == "staged":
        accepted["README.md"] = HAND_EDIT
    with pytest.raises(publisher.PublicationRefused):
        run(V2_MODEL, api, publish=fault == "publish", staged=accepted, preflight=True,
            auth_api=api if fault == "fallback" else None,
            write_card=None if fault == "no_approval" else approval)
    assert not {"create_commit", "create_repo"} & set(api.names())


def test_dataset_preflight_and_writer_share_the_same_byte_constraints():
    base = package(DATASET)
    api = FakeApi(DATASET, base)
    permitted = sorted(DATASET.replace_paths)
    digest = publisher.evidence_for(base)
    approval = {
        "profile": DATASET.key, "target": DATASET.repo_id,
        "schema": "szl.oac-v1-dataset-reviewed-holo-adoption/v1",
        "permitted_delta": permitted, "reviewed_parent": PARENT,
        "source_base_revision": BASE, "live_inventory": sorted([*base, ".gitattributes"]),
        "files": [dict(kind="live", path=k, **v) for k, v in digest.items()]
                 + [dict(kind="candidate", path=k, **digest[k]) for k in permitted],
    }
    report, _ = run(DATASET, api, publish=False, preflight=True, write_dataset=approval)
    assert report["state"] == "NO_CHANGE" and report["head_after"] == PARENT
    for publish in (False, True):
        bad = {**base, **{p: b"unreviewed" for p in permitted}}
        refused(DATASET, api, "release bytes", publish=publish, preflight=not publish,
                staged=bad, write_dataset=approval)
        duplicate = {**base, "README.md": b"---\ntags: []\n---\n\n" + CARD}
        refused(DATASET, api, "multiple metadata headers", publish=publish, preflight=not publish,
                staged=duplicate, write_dataset=approval)
    assert "create_repo" not in api.names()


def test_cli_preflight_never_uses_fallback_or_write_credentials(monkeypatch, tmp_path):
    api = FakeApi(MODEL, None)
    seen = fake_clients(monkeypatch, api)
    monkeypatch.setattr(publisher, "assert_current_main", lambda _: None)
    output = tmp_path / "preflight.json"
    code = publisher.main([
        "--profile", MODEL.key, "--source-revision", real_head(), "--release-preflight",
        "--report", str(output),
    ], environ={**CI, "HF_READONLY_TOKEN": "readonly-synthetic"})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert seen["token"] is False and report["release_preflight"]
    assert code == 1 and report["state"] == "REFUSED"
    assert api.names() == ["repo_info"]


def test_cli_cannot_omit_model_evidence_by_leaving_out_flags(monkeypatch, tmp_path):
    head = real_head()
    api = FakeApi(MODEL, publisher.staged_package(MODEL, head))
    fake_clients(monkeypatch, api)
    monkeypatch.setattr(publisher, "assert_current_main", lambda _: None)
    output = tmp_path / "omitted-pin.json"
    code = publisher.main(["--profile", MODEL.key, "--source-revision", head,
                           "--publish", "--report", str(output)], environ=CI)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED"
    assert report["expected_parent"]["matches"] is False
    assert "create_commit" not in api.names()


def test_private_refusal_redacts_unexpected_hub_names(monkeypatch, tmp_path, capsys):
    head = real_head()
    private_name = "private-unexpected-file.txt"
    private = FakeApi(MODEL, {private_name: b"sensitive"}, private=True)
    anonymous = FakeApi(MODEL, None)

    def clients(token, _cache):
        api = anonymous if token is False else private
        return {"version": "1.23.0", "api": api, "read_file": api.read_file,
                "not_found": Missing, "operation_factory": Operation}

    monkeypatch.setattr(publisher, "hub_clients", clients)
    output = tmp_path / "hidden.json"
    code = publisher.main(["--profile", MODEL.key, "--source-revision", head,
                           "--report", str(output)], environ={"HF_READONLY_TOKEN": TOKEN})
    text = output.read_text(encoding="utf-8")
    assert code == 1 and json.loads(text)["redacted"]
    assert private_name not in text + capsys.readouterr().out
    assert PARENT not in text and TOKEN not in text


def test_public_dataset_review_is_exact_bounded_and_never_a_write_grant():
    before = package(DATASET)
    after = {**before, "README.md": b"changed\r\n", "assets/szl-card/org-context.svg": b"<svg/>"}
    approval = {
        "profile": DATASET.key, "target": DATASET.repo_id, "reviewed_parent": PARENT,
        "adopted_paths": ["README.md", "assets/szl-card/org-context.svg"],
        "files": [dict(kind=kind, path=path, **ev)
                  for kind, data in (("base", before), ("live", after))
                  for path, ev in publisher.evidence_for(data).items()],
    }
    changes = publisher.public_card_changes(DATASET, approval, PARENT, before, after)
    assert [c["path"] for c in changes] == approval["adopted_paths"]
    assert changes[0]["lines"] == ["changed\r\n"]
    assert publisher.public_card_changes(DATASET, approval, NEW, before, after) == []
    assert publisher.public_card_changes(MODEL, approval, PARENT, before, after) == []
    drifted = {**after, "data/test.jsonl": b"unexpected"}
    assert publisher.public_card_changes(DATASET, approval, PARENT, before, drifted) == []
    assert publisher.public_card_changes(DATASET, approval, PARENT, after, after) == []
    with pytest.raises(publisher.PublicationRefused, match="outside replace_paths"):
        publisher.plan_delta(DATASET, before, after)


@pytest.mark.parametrize("mode", ["observe", "preflight", "publish"])
@pytest.mark.parametrize("notice", [
    b"- szl-kind:card-only", b"- szl-audit:2026-12-21",
    b"> **What this repository is (audited).** Card only.",
    b"> DISCLAIMER (LAP282, estate policy): Preserve this warning.",
])
def test_reviewed_v2_parent_cannot_authorize_notice_removal(mode, notice):
    _, _, _, approval = reconciliation_fixture()
    live = package(V2_MODEL, **{"README.md": CARD + b"\r\n" + notice + b"\r\n"})
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    for row in approval["files"]:
        if row["kind"] == "live" and row["path"] == "README.md":
            row.update(publisher.evidence_for(live)["README.md"])
    api = FakeApi(V2_MODEL, live)
    if mode == "observe":
        report, _ = run(V2_MODEL, api, publish=False, staged=staged)
        assert report["owner_notices_removed"] and report["state"] == "DELTA"
    else:
        refused(V2_MODEL, api, "remove owner notices", publish=mode == "publish",
                preflight=mode == "preflight", staged=staged, write_card=approval)
    assert not {"create_commit", "create_repo"} & set(api.names())


def test_v2_owner_notice_survives_line_ending_normalization():
    notice = b"> DISCLAIMER (LAP282, estate policy): Keep this."
    live = package(V2_MODEL, **{"README.md": CARD + b"\r\n" + notice + b"\r\n"})
    staged = package(V2_MODEL, **{"README.md": NEW_CARD + b"\n" + notice + b"\n"})
    report, _ = run(V2_MODEL, FakeApi(V2_MODEL, live), publish=False, staged=staged)
    assert report["owner_notices_removed"] is False


def test_reviewed_approval_is_independently_digest_pinned():
    raw = (ROOT / "docs/oac-v2-card-parent-2026-10-13.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    assert approval["reviewed_parent"] == "bfd93a124bf0772d51a2dd39c217fc05fba0dda9"
    forged = dict(approval, reviewed_parent=NEW)
    with pytest.raises(publisher.PublicationRefused, match="reviewed digest"):
        publisher.parse_reviewed_card_approval(json.dumps(forged).encode())


def test_v1_reviewed_approval_is_digest_pinned():
    raw = (ROOT / "docs/oac-v1-card-parent-2026-12-20.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    assert approval["schema"] == "szl.oac-v1-reviewed-card-parent/v1"
    assert approval["profile"] == "oac-v1-model"
    assert approval["reviewed_parent"] == "8e0a1224790299b099965035eff9415a4b78d366"
    forged = dict(approval, reviewed_parent=NEW)
    with pytest.raises(publisher.PublicationRefused, match="reviewed digest"):
        publisher.parse_reviewed_card_approval(json.dumps(forged).encode())


def test_reviewed_approval_rebind_is_readme_only():
    raw = (ROOT / "docs/oac-v2-card-parent-2026-10-13.json").read_bytes()
    approval = publisher.parse_reviewed_card_approval(raw)
    assert approval["permitted_delta"] == ["README.md"]
    assert approval["previous_expected_parent"] == "7a5a943a81fbcf88a271379e696d17ded04c0ea6"
    by_kind: dict[tuple[str, str], str] = {}
    for row in approval["files"]:
        by_kind[(row["kind"], row["path"])] = row["sha256"]
    shared = sorted(path for kind, path in by_kind if kind == "source")
    assert shared
    for path in shared:
        if path == "README.md":
            assert by_kind[("live", path)] != by_kind[("source", path)]
        else:
            assert by_kind[("live", path)] == by_kind[("source", path)]
    assert ".gitattributes" in approval["live_inventory"]


@pytest.mark.parametrize("new_head", [NEW, None])
def test_reconciliation_requires_the_mutable_head_to_stay_at_the_snapshot(new_head):
    report, git, api, approval = reconciliation_fixture()
    publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    api.head = new_head
    with pytest.raises(publisher.PublicationRefused, match="reviewed-parent confirmation"):
        publisher.confirm_reviewed_parent(api, V2_MODEL, report, not_found=Missing)
    assert "create_commit" not in api.names()


def test_reconciliation_reconfirms_current_parent_without_writing():
    report, git, api, approval = reconciliation_fixture()
    publisher.assert_expected_delta(V2_MODEL, BASE, SOURCE, report, git=git, reviewed_parent=approval)
    publisher.confirm_reviewed_parent(api, V2_MODEL, report, not_found=Missing)
    assert report["expected_delta_since"]["reviewed_reconciliation"]["live_head_reconfirmed"] == PARENT
    assert "create_commit" not in api.names()


@pytest.mark.parametrize(
    ("base_drop", "hub_drop", "drift"),
    [
        ("example_input.json", None, "example_input.json"),  # on the Hub, not in the base
        (None, "LICENSE", "LICENSE"),  # in the base, not on the Hub
    ],
)
def test_expected_delta_refuses_a_path_present_on_one_side_only(base_drop, hub_drop, drift) -> None:
    base, head, hub = package(WIDE), package(WIDE), package(WIDE)
    base.pop(base_drop, None)
    hub.pop(hub_drop, None)
    report, git, _ = dry_run_since(WIDE, base=base, head=head, hub=hub)
    with pytest.raises(publisher.PublicationRefused, match=f"staged bytes: {drift}$"):
        publisher.assert_expected_delta(WIDE, BASE, SOURCE, report, git=git)
    assert report["expected_delta_since"]["hub_drift"] == [drift]


def test_expected_parent_pins_the_inspected_hub_head() -> None:
    report = {"parent_revision": PARENT}
    publisher.assert_expected_parent(PARENT, report)
    assert report["expected_parent"] == {"revision": PARENT, "observed": PARENT, "matches": True}
    with pytest.raises(publisher.PublicationRefused, match="expected parent"):
        publisher.assert_expected_parent(NEW, report)
    assert report["expected_parent"]["matches"] is False
    with pytest.raises(publisher.PublicationRefused, match="full lowercase"):
        publisher.assert_expected_parent("main", {"parent_revision": PARENT})


# --- lookup, create-or-adopt, delta ------------------------------------------


def test_dry_run_reports_the_card_delta_anonymously_and_writes_nothing() -> None:
    staged = package(MODEL, **{"README.md": NEW_CARD})
    api = FakeApi(MODEL, package(MODEL))
    report, fresh = run(MODEL, api, publish=False, staged=staged)
    assert report["state"] == "DELTA"
    assert report["delta"] == ["README.md"]
    assert report["parent_revision"] == PARENT
    assert report["artifacts_unchanged"] is True
    assert report["resolved_repo_id"] == MODEL.repo_id
    assert report["hub_files"] == sorted({".gitattributes", *MODEL.files})
    assert report["mode"] == "dry_run" and report["lookup"] == "anonymous"
    assert fresh == []
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


@pytest.mark.parametrize("publish", [False, True])
def test_identical_hub_is_no_change_without_a_commit(publish: bool) -> None:
    api = FakeApi(DATASET, package(DATASET))
    report, fresh = run(DATASET, api, publish=publish)
    assert report["state"] == "NO_CHANGE"
    assert report["delta"] == []
    assert report["parent_revision"] == PARENT
    assert report["head_after"] == PARENT
    assert api.names().count("repo_info") == 2
    assert fresh == ([SOURCE] if publish else [])
    assert "create_commit" not in api.names()


@pytest.mark.parametrize("publish", [False, True])
def test_no_change_refuses_a_hub_head_that_moves_during_snapshot(publish: bool) -> None:
    api = FakeApi(DATASET, package(DATASET))
    original = api.read_file
    moved = False

    def concurrent_writer(profile, path, revision):
        nonlocal moved
        raw = original(profile, path, revision)
        if not moved:
            api.head = "f" * 40
            moved = True
        return raw

    api.read_file = concurrent_writer
    refused(DATASET, api, "Hub head moved before NO_CHANGE confirmation", publish=publish)
    assert api.names().count("repo_info") == 2


@pytest.mark.parametrize("publish", [False, True])
def test_absent_target_without_create_permission_is_refused(publish: bool) -> None:
    api = FakeApi(MODEL, None)
    refused(MODEL, api, "may not create", publish=publish)
    assert "create_repo" not in api.names()


def test_dry_run_reports_create_for_a_create_profile_without_creating() -> None:
    api = FakeApi(CREATE_ONLY, None)
    report, _ = run(CREATE_ONLY, api, publish=False)
    assert report["state"] == "CREATE_CANDIDATE_UNVERIFIED"
    assert report["target_observation"] == "UNRESOLVED_PRIVATE_OR_MISSING"
    assert report["hub_before"] is None and report["parent_revision"] is None
    assert report["delta"] == sorted(MODEL.files)
    assert "create_repo" not in api.names()


@pytest.mark.parametrize("hidden_existing", [False, True])
def test_anonymous_not_found_is_unverified_even_for_a_hidden_existing_target(
    hidden_existing: bool,
) -> None:
    staged = package(CREATE_V2)
    api = FakeApi(CREATE_V2, staged if hidden_existing else None, hidden=hidden_existing)
    git = FakeGit({BASE: {}, SOURCE: tree(CREATE_V2, staged)})
    report, _ = run(CREATE_V2, api, publish=False, staged=staged, git=git)
    publisher.assert_expected_delta(CREATE_V2, BASE, SOURCE, report, git=git)
    assert report["state"] == "CREATE_CANDIDATE_UNVERIFIED"
    assert report["expected_delta_since"] == {
        "base_revision": BASE, "parent_revision": None,
        "hub_equals_base": None, "hub_drift": None,
        "delta": sorted(CREATE_V2.files), "verification": "UNAVAILABLE",
    }
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


def test_unresolved_target_cannot_verify_a_nonempty_base() -> None:
    staged = package(CREATE_V2)
    git = FakeGit({BASE: tree(CREATE_V2, staged), SOURCE: tree(CREATE_V2, staged)})
    report, _ = run(CREATE_V2, FakeApi(CREATE_V2, None), publish=False, staged=staged, git=git)
    with pytest.raises(publisher.PublicationRefused, match="base has staged files"):
        publisher.assert_expected_delta(CREATE_V2, BASE, SOURCE, report, git=git)
    assert report["expected_delta_since"]["hub_equals_base"] is None


def test_publish_creates_only_in_the_not_found_branch_then_commits() -> None:
    api = FakeApi(CREATE_ONLY, None)
    report, _ = run(CREATE_ONLY, api, publish=True)
    assert ("create_repo", MODEL.repo_id, "model", False, False) in api.calls
    assert report["repository_created"] is True
    assert report["parent_revision"] == CREATED
    assert api.commit_kwargs["parent_commit"] == CREATED
    assert report["delta"] == sorted(MODEL.files)
    assert report["artifacts_unchanged"] is False
    assert report["state"] == "PUBLISHED"


def test_concurrent_create_is_refused_by_exist_ok_false() -> None:
    api = FakeApi(CREATE_ONLY, None, create_error=RuntimeError("synthetic 409: repository exists"))
    with pytest.raises(publisher.PublicationRefused, match="atomically created"):
        run(CREATE_ONLY, api, publish=True)
    assert api.names().count("create_repo") == 1
    assert "create_commit" not in api.names()


def test_main_moving_before_create_prevents_the_external_effect() -> None:
    api = FakeApi(CREATE_V2, None)
    calls: list[str] = []

    def stale_before_create(revision: str) -> None:
        calls.append(revision)
        if len(calls) == 2:
            raise publisher.PublicationRefused("publication source no longer owns current main")

    with pytest.raises(publisher.PublicationRefused, match="no longer owns"):
        run(CREATE_V2, api, publish=True, fresh=stale_before_create)
    assert calls == [SOURCE, SOURCE]
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


def test_an_existing_empty_repository_is_adopted_not_recreated() -> None:
    api = FakeApi(CREATE_ONLY, {})
    report, _ = run(CREATE_ONLY, api, publish=True)
    assert "create_repo" not in api.names()
    assert report["repository_created"] is False
    assert report["delta"] == sorted(CREATE_ONLY.files)
    assert report["state"] == "PUBLISHED"


@pytest.mark.parametrize("publish", [False, True])
def test_an_existing_exact_create_target_is_no_change(publish: bool) -> None:
    api = FakeApi(CREATE_ONLY, package(CREATE_ONLY))
    report, _ = run(CREATE_ONLY, api, publish=publish)
    assert report["state"] == "NO_CHANGE" and report["delta"] == []
    assert report["head_after"] == PARENT
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


@pytest.mark.parametrize("publish", [False, True])
def test_create_profile_refuses_a_partially_populated_target(publish: bool) -> None:
    api = FakeApi(CREATE_ONLY, {"README.md": CARD})
    refused(CREATE_ONLY, api, "partial staged package", publish=publish)
    assert "create_repo" not in api.names()


@pytest.mark.parametrize("publish", [False, True])
def test_create_profile_refuses_changed_existing_bytes(publish: bool) -> None:
    api = FakeApi(CREATE_ONLY, package(CREATE_ONLY, **{"model.json": b"synthetic drift\n"}))
    refused(CREATE_ONLY, api, "differing staged bytes: model.json", publish=publish)
    assert "create_repo" not in api.names()


def test_create_profile_never_overwrites_even_if_replace_paths_is_broadened() -> None:
    broad = dataclasses.replace(CREATE_ONLY, replace_paths=CREATE_ONLY.files)
    api = FakeApi(broad, package(broad, **{"README.md": NEW_CARD}))
    refused(broad, api, "differing staged bytes: README.md", publish=True)
    assert "create_repo" not in api.names()


def test_an_extra_hub_file_is_refused_because_nothing_is_deleted() -> None:
    api = FakeApi(MODEL, {**package(MODEL), "notes.txt": b"synthetic\n"})
    refused(MODEL, api, "outside the staged package", publish=True)


def test_a_differing_file_outside_replace_paths_is_refused() -> None:
    api = FakeApi(MODEL, package(MODEL, **{"model.json": b"synthetic drift\n"}))
    refused(MODEL, api, "outside replace_paths: model.json", publish=True)


def test_a_staged_file_missing_on_the_hub_counts_as_delta() -> None:
    hub = package(DATASET)
    hub.pop("data/test.jsonl")
    api = FakeApi(DATASET, hub)
    refused(DATASET, api, "outside replace_paths: data/test.jsonl", publish=False)


@pytest.mark.parametrize("private", [True, None])
def test_a_private_or_unknown_visibility_target_is_refused(private) -> None:
    api = FakeApi(MODEL, package(MODEL), private=private)
    refused(MODEL, api, "private", publish=True)


@pytest.mark.parametrize("private", [True, None])
def test_dry_run_without_a_fallback_keeps_the_private_refusal(private) -> None:
    api = FakeApi(MODEL, package(MODEL), private=private)
    refused(MODEL, api, "private", publish=False)
    assert api.names().count("repo_info") == 1


@pytest.mark.parametrize("anonymous_sees", ["private", "nothing"])
def test_dry_run_resolves_a_private_target_with_the_authenticated_fallback(
    anonymous_sees: str,
) -> None:
    """A private-but-existing target retried with the read credential is resolved."""
    anonymous = FakeApi(
        MODEL,
        None if anonymous_sees == "nothing" else package(MODEL),
        private=True,
        hidden=anonymous_sees == "nothing",
    )
    authenticated = FakeApi(MODEL, package(MODEL), private=True)
    report, _ = run(MODEL, anonymous, publish=False, auth_api=authenticated)
    assert report["state"] == "NO_CHANGE"
    assert report["lookup"] == "authenticated-fallback"
    assert report["target_observation"] == "PRIVATE_AUTHENTICATED"
    assert report["resolved_repo_id"] == MODEL.repo_id
    assert report["parent_revision"] == PARENT and report["head_after"] == PARENT
    # Every target read after the retry goes through the authenticated client.
    assert anonymous.names().count("read") == 0
    assert authenticated.names().count("repo_info") == 2
    assert "create_repo" not in authenticated.names() and "create_commit" not in authenticated.names()


def test_dry_run_fallback_accepts_a_public_target_it_alone_can_see() -> None:
    anonymous = FakeApi(MODEL, None)
    authenticated = FakeApi(MODEL, package(MODEL), private=False)
    report, _ = run(MODEL, anonymous, publish=False, auth_api=authenticated)
    assert report["state"] == "NO_CHANGE"
    assert report["lookup"] == "authenticated-fallback"
    assert report["target_observation"] == "PUBLIC"


def test_a_public_target_never_touches_the_fallback() -> None:
    anonymous = FakeApi(MODEL, package(MODEL))
    authenticated = FakeApi(MODEL, package(MODEL))
    report, _ = run(MODEL, anonymous, publish=False, auth_api=authenticated)
    assert report["lookup"] == "anonymous" and report["target_observation"] == "PUBLIC"
    assert authenticated.names() == []


def test_fallback_leaves_a_truly_missing_target_unresolved_and_no_create() -> None:
    anonymous = FakeApi(MODEL, None)
    authenticated = FakeApi(MODEL, None)
    refused(MODEL, anonymous, "may not create", publish=False, auth_api=authenticated)
    assert authenticated.names() == ["repo_info"]
    assert "create_repo" not in authenticated.names()


def test_fallback_still_refuses_a_redirected_or_headless_target() -> None:
    anonymous = FakeApi(MODEL, None)
    authenticated = FakeApi(
        MODEL, package(MODEL), resolved_id="SZLHOLDINGS/oac-ops-health-v1-renamed")
    refused(MODEL, anonymous, "renamed or redirected", publish=False, auth_api=authenticated)
    authenticated = FakeApi(MODEL, package(MODEL), private=None)
    refused(MODEL, anonymous, "visibility is unknown to both reads",
            publish=False, auth_api=authenticated)


def test_publish_never_uses_the_authenticated_fallback() -> None:
    anonymous = FakeApi(MODEL, package(MODEL), private=True)
    authenticated = FakeApi(MODEL, package(MODEL), private=True)
    refused(MODEL, anonymous, "private", publish=True, auth_api=authenticated)
    assert authenticated.names() == []


def test_a_renamed_or_redirected_target_is_refused() -> None:
    api = FakeApi(MODEL, package(MODEL), resolved_id="SZLHOLDINGS/oac-ops-health-v1-renamed")
    refused(MODEL, api, "renamed or redirected", publish=True)


def test_the_resolved_id_comparison_is_case_insensitive() -> None:
    api = FakeApi(MODEL, package(MODEL), resolved_id=MODEL.repo_id.lower())
    report, _ = run(MODEL, api, publish=False)
    assert report["state"] == "NO_CHANGE"


@pytest.mark.parametrize("bad", ["../x", "a\\b", "", "a//b", "x\ny"])
def test_unsafe_hub_paths_are_refused(bad: str) -> None:
    api = FakeApi(MODEL, package(MODEL))
    api.revisions[PARENT][bad] = b"x"
    refused(MODEL, api, "unsafe Hub file path", publish=False)


# --- the write -----------------------------------------------------------------


def test_publish_writes_one_parent_pinned_commit_and_reads_every_file_back() -> None:
    staged = package(MODEL, **{"README.md": NEW_CARD})
    api = FakeApi(MODEL, package(MODEL))
    report, fresh = run(MODEL, api, publish=True, staged=staged)
    kwargs = api.commit_kwargs
    assert kwargs["parent_commit"] == PARENT
    assert (kwargs["repo_id"], kwargs["repo_type"]) == (MODEL.repo_id, "model")
    assert kwargs["revision"] == "main" and kwargs["create_pr"] is False
    assert [op.path_in_repo for op in kwargs["operations"]] == ["README.md"]
    assert kwargs["commit_message"] == f"Publish README.md from szl-forge {SOURCE[:12]}"
    assert f"https://github.com/szl-holdings/szl-forge/commit/{SOURCE}" in kwargs["commit_description"]
    assert "Artifacts unchanged" in kwargs["commit_description"]
    assert report["state"] == "PUBLISHED"
    assert report["new_revision"] == NEW and report["head_after"] == NEW
    assert set(report["readback"]) == set(MODEL.files)
    assert all(item["matches"] for item in report["readback"].values())
    assert report["readback"]["README.md"]["sha256"] == hashlib.sha256(NEW_CARD).hexdigest()
    assert fresh == [SOURCE, SOURCE]
    assert api.calls.index(("create_commit",)) > max(
        i for i, call in enumerate(api.calls) if call[0] == "read" and call[2] == PARENT
    )


def test_a_lost_fresh_main_race_touches_no_hub_api() -> None:
    api = FakeApi(MODEL, package(MODEL))

    def stale(_revision: str) -> None:
        raise publisher.PublicationRefused("publication source no longer owns current main")

    with pytest.raises(publisher.PublicationRefused, match="no longer owns current main"):
        run(MODEL, api, publish=True, fresh=stale)
    assert api.calls == []


def test_main_moving_before_the_write_prevents_the_commit() -> None:
    api = FakeApi(MODEL, package(MODEL))
    calls: list[str] = []

    def second_call_fails(revision: str) -> None:
        calls.append(revision)
        if len(calls) == 2:
            raise publisher.PublicationRefused("publication source no longer owns current main")

    refused(MODEL, api, "no longer owns", publish=True,
            staged=package(MODEL, **{"README.md": NEW_CARD}), fresh=second_call_fails)


def test_a_moved_hub_parent_fails_the_compare_and_swap() -> None:
    api = FakeApi(MODEL, package(MODEL))
    original = api.read_file

    def concurrent_writer(profile, path, revision):
        api.head = "f" * 40
        return original(profile, path, revision)

    api.read_file = concurrent_writer
    with pytest.raises(RuntimeError, match="412"):
        run(MODEL, api, publish=True, staged=package(MODEL, **{"README.md": NEW_CARD}))
    assert NEW not in api.revisions


def test_a_client_without_the_commit_origin_contract_is_refused_before_writing() -> None:
    api = FakeApi(MODEL, package(MODEL))

    def operation(**kwargs):
        return SimpleNamespace(**kwargs)

    report = publisher.base_report(MODEL, SOURCE, True)
    staged = package(MODEL, **{"README.md": NEW_CARD})
    with pytest.raises(publisher.PublicationRefused, match="commit-origin contract"):
        publisher.execute(
            MODEL, SOURCE, report, api=api, read_file=api.read_file, publish=True,
            not_found=Missing, operation_factory=operation, fresh_main=lambda _: None,
            git=FakeGit({SOURCE: tree(MODEL, staged)}),
        )
    assert "create_commit" not in api.names()


def test_a_commit_that_never_reached_the_server_is_not_success() -> None:
    api = FakeApi(MODEL, package(MODEL), commit_lands=False)
    with pytest.raises(publisher.PublicationRefused, match="expected-parent server commit"):
        run(MODEL, api, publish=True, staged=package(MODEL, **{"README.md": NEW_CARD}))


def test_a_readback_mismatch_fails_the_publication() -> None:
    api = FakeApi(MODEL, package(MODEL))
    api.after_commit = lambda hub: hub.revisions[NEW].update({"README.md": b"corrupted\n"})
    with pytest.raises(publisher.PublicationRefused, match="readback mismatch: README.md"):
        run(MODEL, api, publish=True, staged=package(MODEL, **{"README.md": NEW_CARD}))


def test_a_head_that_moves_after_publication_fails_the_publication() -> None:
    api = FakeApi(MODEL, package(MODEL))

    def move(hub):
        hub.revisions["f" * 40] = dict(hub.revisions[NEW])
        hub.head = "f" * 40

    api.after_commit = move
    with pytest.raises(publisher.PublicationRefused, match="head moved after publication"):
        run(MODEL, api, publish=True, staged=package(MODEL, **{"README.md": NEW_CARD}))


def test_commit_text_names_changed_artifacts_when_more_than_the_card_changes() -> None:
    message, description = publisher.commit_text(MODEL, SOURCE, PARENT, ["README.md", "model.json"])
    assert message == f"Publish README.md, model.json from szl-forge {SOURCE[:12]}"
    assert "Changed paths: README.md, model.json" in description
    assert "Artifacts unchanged" not in description


# --- fresh main -----------------------------------------------------------------


def install_git(monkeypatch, *, local=SOURCE, remote=None):
    calls = []
    remote = f"{SOURCE}\t{MAIN}\n" if remote is None else remote

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["cwd"] == publisher.ROOT and kwargs["check"] is False
        return SimpleNamespace(returncode=0, stdout=local + "\n" if len(calls) == 1 else remote,
                               stderr="")

    monkeypatch.setattr(publisher.subprocess, "run", fake_run)
    return calls


def test_fresh_main_queries_the_canonical_public_source(monkeypatch) -> None:
    calls = install_git(monkeypatch)
    publisher.assert_current_main(SOURCE)
    assert calls == [
        ["git", "rev-parse", "--verify", "HEAD"],
        ["git", "ls-remote", "--exit-code", "https://github.com/szl-holdings/szl-forge.git", MAIN],
    ]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"local": PARENT}, "checkout does not match"),
        ({"remote": f"{PARENT}\t{MAIN}\n"}, "no longer owns current main"),
        ({"remote": f"{SOURCE}\t{MAIN}\n{PARENT}\t{MAIN}\n"}, "one exact revision"),
        ({"remote": f"{SOURCE}\trefs/heads/dev\n"}, "one exact revision"),
    ],
)
def test_fresh_main_fails_closed(monkeypatch, kwargs, match) -> None:
    install_git(monkeypatch, **kwargs)
    with pytest.raises(publisher.PublicationRefused, match=match):
        publisher.assert_current_main(SOURCE)


def test_fresh_main_rejects_a_symbolic_revision_without_querying_git(monkeypatch) -> None:
    calls = install_git(monkeypatch)
    with pytest.raises(publisher.PublicationRefused, match="exact source revision"):
        publisher.assert_current_main("main")
    assert calls == []


# --- command line ----------------------------------------------------------------

TOKEN = "hf_" + "Q" * 34
CI = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_REPOSITORY": "szl-holdings/szl-forge",
    "GITHUB_REF": MAIN,
    "HF_TOKEN": TOKEN,
}


def fake_clients(monkeypatch, api, *, version="1.23.0"):
    seen: dict = {}

    def clients(token, cache_dir):
        seen["token"] = token
        return {
            "version": version,
            "api": api,
            "read_file": api.read_file,
            "not_found": Missing,
            "operation_factory": Operation,
        }

    monkeypatch.setattr(publisher, "hub_clients", clients)
    return seen


def test_hidden_target_create_collision_has_blocked_secret_free_receipt(
    monkeypatch, tmp_path,
) -> None:
    class CreateDenied(RuntimeError):
        def __init__(self) -> None:
            super().__init__(f"synthetic provider rejection containing {TOKEN}")
            self.response = SimpleNamespace(status_code=409)

    head = real_head()
    api = FakeApi(CREATE_V2, package(CREATE_V2), hidden=True, create_error=CreateDenied())
    fake_clients(monkeypatch, api)
    monkeypatch.setattr(publisher, "PROFILES", {CREATE_V2.key: CREATE_V2})
    monkeypatch.setattr(publisher, "assert_current_main", lambda _: None)
    output = tmp_path / "hidden-collision.json"
    code = publisher.main([
        "--profile", CREATE_V2.key, "--source-revision", head,
        "--publish", "--allow-create", "--report", str(output),
    ], environ=CI)
    raw = output.read_text(encoding="utf-8")
    report = json.loads(raw)
    assert code == 1 and report["state"] == "BLOCKED"
    assert report["target_observation"] == "UNRESOLVED_PRIVATE_OR_MISSING"
    assert report["target_create_failure_type"] == "CreateDenied"
    assert report["target_create_status_code"] == 409
    assert report["repository_created"] is False and report["commit_attempted"] is False
    assert api.names().count("create_repo") == 1
    assert "create_commit" not in api.names()
    assert TOKEN not in raw and report["secret_values_recorded"] is False


def test_cli_dry_run_is_anonymous_and_records_the_real_staged_package(monkeypatch, tmp_path) -> None:
    head = real_head()
    api = FakeApi(MODEL, publisher.staged_package(MODEL, head))
    seen = fake_clients(monkeypatch, api)
    output = tmp_path / "dry-run.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", head,
                           "--report", str(output)], environ={"HF_TOKEN": TOKEN})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0 and seen["token"] is False
    assert report["state"] == "NO_CHANGE" and report["lookup"] == "anonymous"
    assert set(report["staged"]) == set(MODEL.files)
    assert TOKEN not in output.read_text(encoding="utf-8")


def test_cli_dry_run_uses_hf_readonly_token_only_as_a_fallback(monkeypatch, tmp_path) -> None:
    head = real_head()
    anonymous = FakeApi(MODEL, None)
    authenticated = FakeApi(MODEL, publisher.staged_package(MODEL, head), private=True)
    tokens: list = []

    def clients(token, cache_dir):
        tokens.append(token)
        api = anonymous if token is False else authenticated
        return {"version": "1.23.0", "api": api, "read_file": api.read_file,
                "not_found": Missing, "operation_factory": Operation}

    monkeypatch.setattr(publisher, "hub_clients", clients)
    output = tmp_path / "dry-run.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", head,
                           "--report", str(output)],
                          environ={"HF_TOKEN": TOKEN, "HF_READONLY_TOKEN": "readonly-synthetic"})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0 and tokens == [False, "readonly-synthetic"]
    assert report["state"] == "NO_CHANGE" and report["lookup"] == "authenticated-fallback"
    assert report["target_observation"] == "PRIVATE_AUTHENTICATED"
    raw = output.read_text(encoding="utf-8")
    assert "readonly-synthetic" not in raw and TOKEN not in raw
    assert report["redacted"] and report["parent_revision"] is None
    assert not {"hub_before", "hub_files", "staged"} & report.keys()


def test_cli_expected_delta_refuses_a_hub_that_is_not_at_the_base(monkeypatch, tmp_path) -> None:
    head = real_head()
    hub = publisher.staged_package(MODEL, head)
    hub["README.md"] = CARD
    fake_clients(monkeypatch, FakeApi(MODEL, hub))
    output = tmp_path / "dry-run.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", head,
                           "--expect-delta-since", head, "--report", str(output)], environ={})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED"
    assert report["delta"] == ["README.md"]
    assert report["expected_delta_since"] == {
        "base_revision": head,
        "parent_revision": PARENT,
        "hub_equals_base": False,
        "hub_drift": ["README.md"],
        "delta": [],
    }


def test_cli_dry_run_expectations_pin_the_base_bytes_and_the_parent(monkeypatch, tmp_path) -> None:
    base, head = package(MODEL), package(MODEL, **{"README.md": NEW_CARD})
    monkeypatch.setattr(publisher, "_git", FakeGit({BASE: tree(MODEL, base), SOURCE: tree(MODEL, head)}))
    args = ["--profile", "oac-v1-model", "--source-revision", SOURCE, "--expect-delta-since", BASE]

    fake_clients(monkeypatch, FakeApi(MODEL, base))
    output = tmp_path / "at-base.json"
    code = publisher.main([*args, "--expect-parent", PARENT, "--report", str(output)], environ={})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0 and report["state"] == "DELTA" and report["delta"] == ["README.md"]
    assert report["expected_delta_since"]["hub_equals_base"] is True
    assert report["expected_parent"] == {"revision": PARENT, "observed": PARENT, "matches": True}

    output = tmp_path / "parent-moved.json"
    code = publisher.main([*args, "--expect-parent", NEW, "--report", str(output)], environ={})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED" and "expected parent" in report["refusal"]

    # A hand edit on the Hub keeps the same delta path list but is refused on bytes.
    fake_clients(monkeypatch, FakeApi(MODEL, package(MODEL, **{"README.md": HAND_EDIT})))
    output = tmp_path / "hand-edit.json"
    code = publisher.main([*args, "--report", str(output)], environ={})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED" and report["delta"] == ["README.md"]
    assert report["expected_delta_since"]["hub_drift"] == ["README.md"]


def test_cli_publish_is_refused_outside_the_canonical_main_workflow(monkeypatch, tmp_path) -> None:
    called = []
    monkeypatch.setattr(publisher, "hub_clients", lambda *args: called.append(args))
    environments = ({}, {**CI, "GITHUB_REF": "refs/heads/claude/x"},
                    {**CI, "GITHUB_REPOSITORY": "someone/szl-forge"}, {**CI, "GITHUB_ACTIONS": ""})
    for index, environ in enumerate(environments):
        output = tmp_path / f"publish-{index}.json"
        code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE,
                               "--publish", "--report", str(output)], environ=environ)
        report = json.loads(output.read_text(encoding="utf-8"))
        assert code == 1 and report["state"] == "REFUSED"
        assert "canonical main workflow" in report["refusal"]
    assert called == []


def test_cli_publish_requires_a_token_and_the_reviewed_client(monkeypatch, tmp_path) -> None:
    called = []
    monkeypatch.setattr(publisher, "hub_clients", lambda *args, **kwargs: called.append(args))
    output = tmp_path / "no-token.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE, "--publish",
                           "--report", str(output)],
                          environ={**CI, "HF_TOKEN": "", "HF_READONLY_TOKEN": "readonly-synthetic"})
    assert code == 1 and "HF_TOKEN is required" in json.loads(output.read_text(encoding="utf-8"))["refusal"]
    assert called == []
    assert "readonly-synthetic" not in output.read_text(encoding="utf-8")
    api = FakeApi(MODEL, package(MODEL))
    fake_clients(monkeypatch, api, version="2.1.1")
    output = tmp_path / "wrong-client.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE, "--publish",
                           "--report", str(output)], environ=CI)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and "reviewed huggingface_hub 1.23.0" in report["refusal"]
    assert api.calls == []
    assert TOKEN not in output.read_text(encoding="utf-8")


def test_cli_publish_success_never_records_the_credential(monkeypatch, tmp_path) -> None:
    head = real_head()
    accepted = publisher.staged_package(MODEL, head)
    hub = {**accepted, "README.md": CARD}
    api = FakeApi(MODEL, hub)
    seen = fake_clients(monkeypatch, api)
    _, _, _, approval = reconciliation_fixture()
    approval.update(schema="szl.oac-v1-reviewed-card-parent/v1",
                    profile=MODEL.key, target=MODEL.repo_id,
                    live_inventory=sorted([*hub, ".gitattributes"]),
                    files=[dict(kind=kind, revision=rev, path=path, **ev)
                           for kind, rev, data in (("live", PARENT, hub), ("source", BASE, accepted))
                           for path, ev in publisher.evidence_for(data).items()])
    monkeypatch.setattr(publisher, "release_evidence", lambda *_: approval)
    fresh: list[str] = []
    monkeypatch.setattr(publisher, "assert_current_main", fresh.append)
    output = tmp_path / "publication.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", head, "--publish",
                           "--report", str(output)], environ=CI)
    text = output.read_text(encoding="utf-8")
    report = json.loads(text)
    assert code == 0 and report["state"] == "PUBLISHED"
    assert report["parent_revision"] == PARENT and report["new_revision"] == NEW
    assert report["delta"] == ["README.md"] and report["lookup"] == "authenticated"
    assert seen["token"] == TOKEN and TOKEN not in text
    assert report["secret_values_recorded"] is False
    assert fresh == [head, head]


def test_cli_refuses_delta_since_when_publishing(tmp_path) -> None:
    output = tmp_path / "publish.json"
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE, "--publish",
                           "--expect-delta-since", BASE, "--report", str(output)], environ=CI)
    assert code == 1 and "dry-run assertion" in json.loads(output.read_text(encoding="utf-8"))["refusal"]


def test_pinned_v2_parent_refuses_wrong_head_before_any_write() -> None:
    staged = package(V2_MODEL)
    api = FakeApi(V2_MODEL, staged)
    with pytest.raises(publisher.PublicationRefused, match="expected parent revision"):
        run(V2_MODEL, api, publish=True, staged=staged, expected_parent=NEW)
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


def test_pinned_v2_parent_refuses_missing_target_before_any_write() -> None:
    api = FakeApi(V2_MODEL, None)
    with pytest.raises(publisher.PublicationRefused, match="pinned Hub parent"):
        run(V2_MODEL, api, publish=True, expected_parent=PARENT)
    assert "create_repo" not in api.names() and "create_commit" not in api.names()


def test_cli_publish_checks_pinned_parent_before_effect(monkeypatch, tmp_path) -> None:
    head = real_head()
    api = FakeApi(V2_MODEL, publisher.staged_package(V2_MODEL, head))
    fake_clients(monkeypatch, api)
    monkeypatch.setattr(publisher, "assert_current_main", lambda _: None)
    output = tmp_path / "wrong-parent.json"
    code = publisher.main([
        "--profile", V2_MODEL.key, "--source-revision", head, "--publish",
        "--expect-parent", NEW, "--report", str(output),
    ], environ=CI)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED"
    assert "requested parent differs from the reviewed parent" in report["refusal"]
    assert api.calls == []


def test_pinned_v2_correction_changes_only_readme_and_uses_hub_cas() -> None:
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    prior = {**staged, "README.md": CARD}
    api = FakeApi(V2_MODEL, prior)
    report, _ = run(V2_MODEL, api, publish=True, staged=staged, expected_parent=PARENT)
    assert report["state"] == "PUBLISHED" and report["delta"] == ["README.md"]
    assert report["expected_parent"]["matches"] is True
    assert report["readback"] and all(x["matches"] for x in report["readback"].values())
    assert api.commit_kwargs["parent_commit"] == PARENT
    assert [op.path_in_repo for op in api.commit_kwargs["operations"]] == ["README.md"]
    assert "create_repo" not in api.names()


def test_pinned_v2_correction_refuses_artifact_drift() -> None:
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    prior = {**staged, "README.md": CARD, "model.json": b"synthetic drift\n"}
    api = FakeApi(V2_MODEL, prior)
    with pytest.raises(publisher.PublicationRefused, match="outside replace_paths: model.json"):
        run(V2_MODEL, api, publish=True, staged=staged, expected_parent=PARENT)
    assert "create_commit" not in api.names()


def test_pinned_v2_correction_refuses_a_parent_race() -> None:
    staged = package(V2_MODEL, **{"README.md": NEW_CARD})
    api = FakeApi(V2_MODEL, {**staged, "README.md": CARD})
    original = api.read_file

    def concurrent_writer(profile, path, revision):
        api.head = "f" * 40
        return original(profile, path, revision)

    api.read_file = concurrent_writer
    with pytest.raises(RuntimeError, match="412"):
        run(V2_MODEL, api, publish=True, staged=staged, expected_parent=PARENT)
    assert NEW not in api.revisions


def test_cli_never_overwrites_an_existing_report(tmp_path) -> None:
    output = tmp_path / "existing.json"
    output.write_text("prior evidence\n", encoding="utf-8")
    code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE,
                           "--report", str(output)], environ={})
    assert code == 1
    assert output.read_text(encoding="utf-8") == "prior evidence\n"


def test_cli_profile_choices_are_the_closed_registry() -> None:
    with pytest.raises(SystemExit):
        publisher.main(["--profile", "operator-chosen", "--source-revision", SOURCE,
                        "--report", "unused.json"], environ={})


def test_create_enabled_publish_requires_an_explicit_grant_before_any_write() -> None:
    for hub_files in (None, {}):
        api = FakeApi(CREATE_ONLY, hub_files)
        dry_report, _ = run(CREATE_ONLY, api, publish=False, grant=False)
        assert dry_report["state"] == (
            "CREATE_CANDIDATE_UNVERIFIED" if hub_files is None else "DELTA"
        )
        with pytest.raises(publisher.PublicationRefused, match="requires --allow-create"):
            run(CREATE_ONLY, api, publish=True, grant=False)
        assert "create_repo" not in api.names()
        assert "create_commit" not in api.names()

    exact = FakeApi(CREATE_ONLY, package(CREATE_ONLY))
    unchanged, _ = run(CREATE_ONLY, exact, publish=True, grant=False)
    assert unchanged["state"] == "NO_CHANGE"
    assert "create_repo" not in exact.names()
    assert "create_commit" not in exact.names()


@pytest.mark.parametrize("initial_files", [None, {}])
def test_cli_allow_create_is_scoped_to_create_enabled_publication(
    monkeypatch, tmp_path, initial_files
) -> None:
    for suffix, flags, expected in (
        ("v1", ["--publish", "--allow-create"], "create-enabled publish profile"),
        ("dry-run", ["--allow-create"], "create-enabled publish profile"),
    ):
        output = tmp_path / f"{suffix}.json"
        code = publisher.main(["--profile", "oac-v1-model", "--source-revision", SOURCE,
                               *flags, "--report", str(output)], environ=CI)
        report = json.loads(output.read_text(encoding="utf-8"))
        assert code == 1 and report["state"] == "REFUSED"
        assert expected in report["refusal"]

    monkeypatch.setattr(publisher, "PROFILES", {CREATE_ONLY.key: CREATE_ONLY})
    head = real_head()
    api = FakeApi(CREATE_ONLY, initial_files)
    fake_clients(monkeypatch, api)
    observed_main: list[str] = []
    monkeypatch.setattr(publisher, "assert_current_main", observed_main.append)
    no_grant = tmp_path / "no-grant.json"
    code = publisher.main(["--profile", CREATE_ONLY.key, "--source-revision", head,
                           "--publish", "--report", str(no_grant)], environ=CI)
    report = json.loads(no_grant.read_text(encoding="utf-8"))
    assert code == 1 and report["state"] == "REFUSED"
    assert "requires --allow-create" in report["refusal"]
    assert "create_repo" not in api.names()
    assert "create_commit" not in api.names()

    with_grant = tmp_path / "with-grant.json"
    code = publisher.main(["--profile", CREATE_ONLY.key, "--source-revision", head,
                           "--publish", "--allow-create", "--report", str(with_grant)],
                          environ=CI)
    report = json.loads(with_grant.read_text(encoding="utf-8"))
    assert code == 0 and report["state"] == "PUBLISHED"
    assert ("create_repo" in api.names()) is (initial_files is None)
    assert "create_commit" in api.names()
    assert observed_main == ([head] * (4 if initial_files is None else 3))
