# SZLHOLDINGS Hugging Face visibility policy (canonical)

Status: PROPOSED (Dec 15, 2026). This document makes no visibility change and grants none.

## 1. One source of truth
- **Machine-readable policy:** `publishing/estate-visibility-policy.json` in szl-holdings/szl-forge (schema `szl.estate-visibility-policy/v1`). It is the only file that declares which Hugging Face assets are public.
- Its rule: an asset is private unless an allowlist entry names the public contract it serves. Bare asset ids are rejected. `public_pending_review` entries carry an owner and a `review_by` date, and a missed date is a violation.
- Every other visibility list is void as policy: the Nov 19 NOT_READY triage, laptop manifests (`hf_privacy_manifest.json`, `flip-plan.json`), "restore everything that was public" snapshots, and per-seat allowlists. Those may be cited as evidence, but they must never drive a write.

## 2. Who may change visibility
1. **One writer lane.** Only the designated visibility-writer lane holds an HF token with write scope on repo settings. Every other seat uses read-only, fine-grained tokens. No seat reads token files from shared disk (for example `C:\SZL\edge-debug`).
2. **Policy first, then the write.** A visibility write is allowed only when it moves the live state toward the policy file at a reviewed commit on szl-forge main. The write cites that commit.
3. **Bulk limit.** A change touching more than 5 assets needs Stephen's named yes with the exact asset list, the policy commit, and a rollback file. Splitting a bulk change into smaller batches to stay under the limit is a violation.
4. **Preflight and receipt.** Before writing, collect the live state in authenticated `TOKEN_VISIBLE` scope, diff it against the policy, and record that diff. After writing, use an authenticated collection to verify each asset's explicit `private` value, and record a receipt of who, which token id, the list, and before and after. For assets made public, also verify anonymous access. An anonymous 404 cannot establish that an asset is private.
5. **No ad-hoc scripts.** One-shot visibility scripts run from Desktop Commander or a laptop are prohibited. Writes go through one reviewed tool in this repo.

## 3. Current gap (measured Dec 15, 2026, about 3:15 AM ET, anonymous Hub API)
| Measure | Count |
|---|---|
| Public SZLHOLDINGS assets (models + datasets + Spaces) | 423 |
| Declared in the policy (allowlist + pending review) | 46 |
| Public and declared | 45 |
| **Public but undeclared** | **378** |
| Declared but not public | 1 |

The live state and the policy disagree for 378 assets. This document does **not** resolve that by flipping anything.

## 4. Decision required (Stephen, named yes)
Pick one. Until then, nobody changes visibility in either direction.
- **A. Ratify the live state.** Generate declared public contracts for the currently public assets that should stay public (owner + contract each, no blanket allowlist), via a reviewed PR to the policy file. Assets nobody can write a contract for go to `public_pending_review` with an owner and a `review_by` date. No flips.
- **B. Enforce the file as it stands.** Make the 378 undeclared assets private through the writer lane, under the bulk rule (named yes + list + rollback). `dataset/SZLHOLDINGS/killinchu-osint-corpus` is declared. At this PR's base, `dataset/SZLHOLDINGS/frontier-54-runs` is absent from the machine policy; [PR #899](https://github.com/szl-holdings/szl-forge/pull/899) proposes its explicitly approved public contract. Confirm that declaration at the reviewed policy commit and recompute the exact affected list before choosing B.

## 5. Related controls (owners)
- Rotate the shared org write token (id 6ab85d79) and issue fine-grained per-lane tokens: Stephen in HF settings, with Amaru as owner.
- Disable the privatize scripts on BETTERWITHAGE (quarantine with a manifest, never delete): DC IN or Kuraka.
- CI should fail when `public_pending_review` has passed its `review_by` date, and when a write lacks a receipt.

Source evidence: the HF org audit log export (2,662 "private" events on Dec 14, all from user betterwithage and token 6ab85d79), matched to Desktop Commander script runs. See Ayni, workcode-resume-20261214 REPORT section 2.
