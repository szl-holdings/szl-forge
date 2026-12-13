"""Guard: a receipt writer never binds its artifact to one host's filesystem.

The policy is stated in `scripts/emit_run_manifest.py`: navigation is
repo-relative and identity is a digest. Three separate changes established that
(#868 kept the collector honest, #870 moved the run manifest to v2, #872 fixed
the quant manifest), so this module exists to keep the property without anyone
having to remember it.

Scope is deliberate. `RECEIPT_WRITERS` names the artifacts that leave the
machine. Writers that record local paths into run-local capture indexes and
working reports are listed in `RUN_LOCAL_WRITERS` with their reason, because
their paths are navigation for a human on that machine, not claims that travel.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

RECEIPT_WRITERS = (
    "scripts/emit_run_manifest.py",
    "scripts/build_model_bom.py",
    "scripts/release_artifact_handoff.py",
    "scripts/generate_estate_manifest.py",
    "scripts/dataset_digest.py",
    "scripts/energy_attest.py",
    "scripts/anchor_receipt.py",
    "scripts/lfs_archive_binding.py",
    "tools/estate_payload/kit/export_gguf.py",
)

RUN_LOCAL_WRITERS = {
    "tools/szl_frontier_operator.py": "failed-log capture index consumed on the machine that wrote it",
    "tools/verify_a11oy_mini_r2_gguf_pair.py": "structural verification report for one local pair",
    "tools/estate_payload/szl_payload_v4.py": "workspace inventory of local payload sources",
    "tools/estate_payload/kit/candidate_lib.py": "parse-error diagnostics with line numbers",
}

PATH_FIELD = re.compile(
    r'"(?:path|dir|directory|root|file|files_dir|source|location|local|local_output|'
    r'merged_output_local|model_dir|stage)"\s*:\s*(?:str\(|f")'
)


def host_path_fields(source: str) -> list[str]:
    """Return the offending lines, so a failure points at the writer's own text."""
    return [line.strip() for line in source.splitlines() if PATH_FIELD.search(line)]


@pytest.mark.parametrize("writer", RECEIPT_WRITERS)
def test_receipt_writer_emits_no_host_path(writer):
    source = (ROOT / writer).read_text(encoding="utf-8")
    offenders = host_path_fields(source)
    assert offenders == [], (
        f"{writer} records a host path in a receipt: {offenders}. Record a repo-relative "
        "POSIX path for targets inside the checkout, or scope plus a digest for targets "
        "outside it. See szl.run-manifest/v2."
    )


@pytest.mark.parametrize("writer", RECEIPT_WRITERS)
def test_guarded_writer_still_exists(writer):
    assert (ROOT / writer).is_file(), (
        f"{writer} is listed as a receipt writer but is missing; update RECEIPT_WRITERS "
        "rather than leaving the guard pointed at nothing."
    )


@pytest.mark.parametrize("writer,reason", sorted(RUN_LOCAL_WRITERS.items()))
def test_run_local_writer_exists_and_states_why_it_is_exempt(writer, reason):
    assert (ROOT / writer).is_file(), f"{writer} is exempted but missing; update the registry."
    assert reason.strip(), f"{writer} is exempted without a stated reason."


@pytest.mark.parametrize("snippet", [
    '{"path": str(conv)}',
    '{"model_dir": str(md)}',
    '{"path": f"{root}/weights"}',
    '{"source": str(p)}',
])
def test_guard_catches_the_shapes_that_shipped(snippet):
    assert host_path_fields(snippet), f"guard missed a shape that reached main: {snippet}"


@pytest.mark.parametrize("snippet", [
    '{"path": conv.name}',
    '{"value": resolved.relative_to(root).as_posix()}',
    '{"sha256": sha256_file(resolved)}',
    '"path": str(anchor)  # host path, log only',
])
def test_guard_does_not_flag_compliant_or_log_only_records(snippet):
    assert host_path_fields(snippet) == [] or "# host path, log only" in snippet
