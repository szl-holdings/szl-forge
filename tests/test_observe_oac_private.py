# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the protected observer. No real Hub data or tokens."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools import observe_oac_private as reader


def test_observer_is_not_a_pr_job_and_splits_credentials():
    wf = yaml.safe_load((Path(__file__).resolve().parents[1] /
                         ".github/workflows/oac-private-observation.yml").read_text(encoding="utf-8"))
    assert set(wf.get("on", wf.get(True))) == {"workflow_dispatch"}
    measure, signer = wf["jobs"]["measure"], wf["jobs"]["attest"]
    assert measure["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert signer["needs"] == ["measure"]
    for job in (measure, signer):
        assert job["runs-on"] == "ubuntu-24.04"
        assert "github.ref_protected" in job["if"] and "refs/heads/main" in job["if"]
    checkout = [s for s in measure["steps"] if "actions/checkout@" in s.get("uses", "")]
    assert len(checkout) == 1
    assert checkout[0]["with"] == {"ref": "${{ github.sha }}", "persist-credentials": False}
    assert json.dumps(wf).count("secrets.") == 1
    assert "secrets.OAC_V1_READ_TOKEN" in json.dumps(measure)
    assert "secrets." not in json.dumps(signer) and "checkout" not in json.dumps(signer)
    assert "inputs." not in "".join(s.get("run", "") for s in measure["steps"])
    assert "subject-digest" in signer["steps"][0]["with"]


@pytest.mark.parametrize("bad", ["fork", "moved", "base", "closed", "ref", "number", "nonhex", None])
def test_identity_is_for_one_open_pr(bad):
    head, base = "a" * 40, "b" * 40
    pr = {"number": 931, "state": "open", "head": {"sha": head, "repo": {"full_name": reader.REPO}},
          "base": {"sha": base, "ref": "main", "repo": {"full_name": reader.REPO}}}
    if bad == "fork":
        pr["head"]["repo"]["full_name"] = "other/repo"
    elif bad == "moved":
        pr["head"]["sha"] = base
    elif bad == "base":
        pr["base"]["sha"] = head
    elif bad == "closed":
        pr["state"] = "closed"
    elif bad == "ref":
        pr["base"]["ref"] = "other"
    elif bad == "number":
        pr["number"] = 930
    elif bad == "nonhex":
        head = pr["head"]["sha"] = "g" * 40
    else:
        reader.identity("931", head, base, pr)
        return
    with pytest.raises(ValueError):
        reader.identity("931", head, base, pr)


@pytest.mark.parametrize("fault", ["public", "moved", "inventory", "missing", "bytes", "renamed", None])
def test_exact_private_snapshot_and_second_read(fault):
    profile = reader.PROFILE
    files = {path: b"test" for path in profile.files}
    listing = sorted([*files, ".gitattributes"])
    rows = reader.hub.evidence_for(files)
    expected = reader.digest({
        "profile": profile.key, "target": profile.repo_id, "revision": reader.OBSERVED_PARENT,
        "inventory": listing,
        "files": [[k, v["bytes"], v["sha256"]] for k, v in sorted(rows.items())],
    })

    class Fake:
        reads = 0

        def repo_info(self, name, **kwargs):
            assert name == profile.repo_id and kwargs["revision"] == "main"
            self.reads += 1
            return SimpleNamespace(id="other/repo" if fault == "renamed" else name,
                                   private=fault != "public",
                                   sha=("f" * 40 if self.reads == 2 and fault == "moved"
                                        else reader.OBSERVED_PARENT))

        def list_repo_files(self, name, **kwargs):
            assert kwargs["revision"] == reader.OBSERVED_PARENT
            if fault == "inventory":
                return listing + ["unexpected"]
            return listing[:-1] if fault == "missing" else listing

    def read(_, path, revision):
        assert revision == reader.OBSERVED_PARENT
        return b"drift" if fault == "bytes" else files[path]

    api = Fake()
    if fault:
        with pytest.raises((ValueError, reader.hub.PublicationRefused)):
            reader.observe(api, read, required=expected)
    else:
        reader.observe(api, read, required=expected)
        assert api.reads == 2
