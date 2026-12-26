# Qualification candidate 01 — transformers 5.25.0 evidence-lab dependency closure

<!-- SPDX-License-Identifier: Apache-2.0 (c) SZL Holdings. Recorded 2026-12-25. -->

**Status: CANDIDATE, CPU-only qualification recorded, NOT production admitted.**

This directory records a new, versioned dependency-qualification candidate for
the Forge evidence lab, per the 2026-12-25 owner dev payload (section 2, Forge
evidence lab lane). It supersedes PR #922's bare one-line bump, which changed
`transformers` to 5.25.0 while retaining incompatible `huggingface-hub`
1.29.0 — a metadata-incompatible edit that cannot resolve and broke the
Evidence Lab source contract.

## What is in here

| File | Role |
|---|---|
| `requirements-candidate.txt` | The direct candidate pins (advisory-driven). |
| `requirements-candidate.lock.txt` | Full resolved closure, universal (Python 3.11 + 3.12), with official PyPI hashes (`uv pip compile --universal --generate-hashes`). |
| `resolver-evidence.txt` | The actual resolver log — real resolution evidence, no `--no-deps`, no altered metadata. |
| `wheel-hashes.json` | Official PyPI metadata (per-file sha256, upload time) for every direct pin, fetched from `pypi.org/pypi/<name>/<version>/json`. |
| `api_compat_check.py` | The import/API-compatibility evidence script (reproducible). |
| `qualification.json` | The machine-readable qualification record: statuses, evidence paths, explicit non-claims, NOT_RUN boundaries. |
| `test-logs/` | Captured outputs: API compat, pip-audit, fixture replay, lock-hash verification, wheel re-hash, torch identity. |

## The candidate lock (metadata-compatible, per the work order)

transformers 5.25.0 · huggingface-hub 2.4.0 · tokenizers 0.23.3 ·
kernels 0.19.3 · safetensors 0.8.0 · hf-xet 1.8.2 and httpx2 2.18.2 resolved
separately by the resolver (httpx2 is a distinct distribution, not httpx
2.0.0; the lab's own httpx stays 0.28.1) · numpy 2.4.6 · pyarrow 25.0.0 ·
fastapi 0.140.13 · uvicorn 0.51.0. Closure: 42 packages.

## Qualification results (recorded 2026-12-25, this laptop, CPU-only)

- **Source integrity: PASS** — the historical `source-manifest.json` verifies
  byte-exact against the untouched evidence-lab tree (`frontier.py test` ran
  `verify_source()` first). The historical release
  `SZL-operational-frontier-2026-09-19`, its `requirements-runtime.txt`
  (sha256 `ef93bb3c…`), and its doctor binding are **unchanged**.
- **API compatibility: PASS** — the exact import surface the lab calls
  (`AutoTokenizer`, `AutoModel`, `AutoModelForQuestionAnswering`,
  `snapshot_download`, `FastAPI`, `TestClient`) imports cleanly under the
  candidate pins.
- **CPU-safe imports: PASS** — Windows x86-64, Python 3.12.10; imports pass
  both without torch and with `torch 2.11.0+cpu` (`torch.version.cuda is
  None`, matching the CI contract's CPU wheel identity). No CUDA, no GPU.
- **Fixture replay: PASS** — `python frontier.py test` under the candidate
  environment: `ALL_LOCAL_TEST_SUITES_PASSED` (184 ok, 1 local symlink
  privilege skip that Linux CI does not hit).
- **Dependency scanner: PASS** — `pip-audit` over the full lock: **no known
  vulnerabilities**; GHSA-p9cj-vqc4-6qf6 is cleared by transformers 5.25.0.
- **Wheel hashes: PASS** — all 238 direct-pin lock digests equal the official
  PyPI digests; the transformers 5.25.0 wheel was downloaded and re-hashed
  to its official sha256.
- **Doctor: NOT_RUN** — the recorded doctor binds the historical runtime
  (hub 1.29.0 / tokenizers 0.23.2) to prepared runs; a candidate-consistent
  doctor needs a new prepared run (~1.73 GB pinned assets + inference),
  which is approved-compute work.
- **Model/QA evaluation + new receipts: NOT_RUN** — approved compute
  required; no laptop model workloads were run.

## What this candidate does NOT claim

It is not a qualified production lock. It does not touch
`operational/evidence_lab/` (the immutable historical bundle). It does not
close the dependabot alert on the historical lab requirements file — that
alert resolves only when a reviewed lab release adopts a qualified lock. It
does not establish model quality or serving readiness.

## Reproduce

Run from the repository root on Linux with Python 3.11 or 3.12 and Node on PATH. Each invocation creates a fresh qualification directory. The replay writes a count and skip report for each suite and rejects incomplete runs. The first pass checks imports with Torch absent. The second checks the pinned CPU wheel, then runs the offline fixture suites. Both commands return JSON and exit nonzero on an environment mismatch.

```bash
set -e
candidate=operational/evidence_lab_qualification/2026-12-25-transformers-525-candidate-01
qualification=$(mktemp -d)
python3 -m venv "$qualification/venv"
py="$qualification/venv/bin/python"
"$py" -m pip install --require-hashes --only-binary=:all: -r "$candidate/requirements-candidate.lock.txt"
"$py" -m pip check
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
"$py" -I -B "$candidate/api_compat_check.py" --torch-mode absent
"$py" -m pip install --only-binary=:all: 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip check
"$py" -I -B "$candidate/api_compat_check.py" --torch-mode cpu
"$py" -I -B .github/scripts/evidence_lab_contracts.py "$qualification/reports"
uvx pip-audit -r "$candidate/requirements-candidate.lock.txt" --no-deps
```

## Adoption path

1. Independent review of this record.
2. On approved compute: prepare a new lab run under this lock, then doctor,
   evaluate, and write new receipts against it.
3. A reviewed evidence-lab release version adopts the qualified lock and
   updates the recorded runtime binding in the same reviewed change. The
   historical release stays untouched as evidence.
