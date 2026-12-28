# SPDX-License-Identifier: Apache-2.0
import json
import os
import stat

import pytest

from scripts import generate_estate_manifest as generator
from scripts import review_oac_visibility as review


def inventory():
    kinds = {kind: [] for kind in generator.KINDS}
    for key, private in [(review.V1, True), (review.SPACE, False), (review.V2, False),
                         (review.DATA.replace("dataset/", "model/"), True)]:
        kind, asset = key.split("/", 1)
        kinds[kind].append({"id": asset, "sha": "a" * 40, "private": private,
                            "siblings": [], "files": []})
    coverage = {k: {"state": "COMPLETE", "pages": 1, "observed_rows": len(v)}
                for k, v in kinds.items()}
    coverage["kernel"]["detail_failures"] = 0
    return generator.build_manifest(kinds, coverage, {}, authenticated=True)


def run_review(tmp_path, data):
    source = tmp_path / "inventory"
    source.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "review"
    review.main(["--manifest", str(source), "--output", str(out)])
    return out


@pytest.mark.skipif(os.name != "posix", reason="owner-only output requires POSIX")
def test_owner_review_preserves_typed_absence_and_actual_privacy(tmp_path, capsys):
    data = inventory()
    path = run_review(tmp_path, data)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    original = path.read_bytes()
    doc = json.loads(original)
    assert set(doc["assets"]) == {review.V1, review.V2, review.SPACE, review.DATA}
    assert doc["assets"][review.DATA]["state"] == "UNOBSERVED"
    assert doc["assets"][review.DATA]["hub_revision"] is None
    assert doc["assets"][review.V1]["state"] == "PRIVATE"
    assert doc["assets"][review.SPACE]["state"] == "PUBLIC"
    assert doc["assets"][review.V2]["hub_revision"] == "a" * 40
    assert doc["visibility_change_authorized"] is doc["publication_authorized"] is False
    assert doc["review_bundled_copies"] == [review.V1, review.V2]
    assert doc["state"] == "HOLD" and "action" not in doc
    assert len(doc["digests"]) == 4 and all(len(v) == 64 for v in doc["digests"].values())
    with pytest.raises(SystemExit):
        run_review(tmp_path, data)
    assert path.read_bytes() == original
    log = capsys.readouterr()
    assert "SZLHOLDINGS" not in log.out + log.err
    assert "a" * 40 not in log.out + log.err


@pytest.mark.parametrize("case", ["public", "partial", "bad_time", "unknown", "missing_revision"])
def test_invalid_observation_produces_no_file(case, tmp_path):
    data = inventory()
    if case == "public": data["collection_scope"] = "ANONYMOUS_PUBLIC"
    if case == "partial": data["collection"]["model"]["state"] = "PARTIAL"
    if case == "bad_time": data["generated_at"] = "2026-12-28"
    if case == "unknown": data["rows"][0]["private"] = None
    if case == "missing_revision": data["rows"][0]["hub_revision"] = None
    with pytest.raises(SystemExit):
        run_review(tmp_path, data)
    assert not (tmp_path / "review").exists()


def test_space_allowlist_cannot_override_a_pending_model_copy():
    with pytest.raises(SystemExit):
        review.check_bundle({review.SPACE}, {review.V1, review.V2})
    with pytest.raises(SystemExit):
        review.check_bundle({review.SPACE, review.V2}, set())
    with pytest.raises(SystemExit):
        review.check_bundle({review.V1, review.V2}, {review.SPACE})
    review.check_bundle({review.SPACE, review.V1, review.V2}, {review.DATA})


def test_existing_bundle_matches_the_two_model_sources():
    root = review.ROOT / "spaces/oac-system-health-lab"
    for path, expected in (("release.json", review.V1), ("release_v2.json", review.V2)):
        release = json.loads((root / path).read_text(encoding="utf-8"))
        assert "model/" + release["hub_model"]["repo_id"] == expected
    assert "dataset/" + json.loads((root / "release.json").read_text())["hub_dataset"]["repo_id"] == review.DATA
    text = (review.ROOT / ".github/workflows/oac-health-space.yml").read_text()
    assert text.index("--check-public-bundle") < text.index("secrets.")
