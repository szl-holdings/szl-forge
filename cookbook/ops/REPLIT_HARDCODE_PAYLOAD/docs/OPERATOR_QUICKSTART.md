# Operator Quickstart

For Stephen P. Lutar Jr., once this payload is running on Replit.

## 30-second sanity check

```bash
bash ./bootstrap.sh         # dashboard + prereq check
bash ./scripts/verify_all.sh
```

The historical D1–D18 report includes required manual evidence. It and the full sweep exit nonzero while that evidence is unavailable. Check the timestamp and result of each report. A failed inventory refresh leaves the previous snapshot in place and prevents the remaining checks from using it.

## Daily ops

```bash
bash ./scripts/pull_pr_state.sh        # refresh PR snapshot (cheap)
bash ./scripts/check_ci_status.sh      # which PRs are red?
bash ./scripts/check_doctrine.sh       # any V6 violations introduced?
```

## When you're ready to merge

The old wave lists are historical. Check each current PR and its required reviews before taking action. Wave 1 supports preview only.

```bash
# Always dry-run first
bash ./scripts/merge_wave.sh --wave 1 --i-am-the-operator

```

Historical wave order:
1. **Hygiene** (41 PRs) — CODEOWNERS, dependabot, CITATION fixes, license headers
2. **Scorecard / security** (11 PRs) — harden-runner bumps, SHA pins, TokenPermissions
3. **CI wire** (3 PRs) — `.github/workflows/ci.yml` baseline on new repos
4. **Fly V9 fleet** (9 PRs) — the substantive feature work
5. **Tail-end** (6 PRs) — anatomy + DOI gate + thesis arxiv

## Before you call any wave done

```bash
bash ./scripts/verify_all.sh
```

Read each report independently. The historical audit cannot authorize a release.

## Operator tasks recorded in May 2026 (historical only)

1. Mark all draft PRs ready-for-review (CTO cannot)
2. Branch-protection upgrades on `lutar-lean`, `vsp-otel`, `agi-forecast`
3. Force-push rebase on `ouroboros-thesis#34`
4. Add a 2nd reviewer to unblock all merges
5. Mint Zenodo DOIs from `_arxiv_zenodo/zenodo_v2/{deposit,lutar_lean_deposit_draft}.json`
6. Submit arXiv from `_arxiv_zenodo/arxiv_v2.zip`
7. License-allowlist policy decision: 7 repos currently use `LicenseRef-SZL-Proprietary` (amaru, a11oy, sentra, terra, vessels, counsel, carlota-jo)
8. DOI rebind for `szl-trust#11` (concept `zenodo.19944926` → versioned `20195368`)
9. OpenSSF Best Practices badge registration

## If something goes wrong

- **gh auth expired:** `gh auth login --git-protocol https --web`
- **Rate-limited:** `gh api rate_limit` to confirm; wait, then re-run
- **Stale PR data:** `bash ./scripts/pull_pr_state.sh` always re-fetches
- **Need to inspect a specific PR:** `gh pr view <N> --repo szl-holdings/<repo> --web`

## Where reports go

`./out/` — overwritten by each run.
- `verify_all_summary.md`
- `ci_status.md` + `ci_status.json`
- `doctrine_report.md`
- `anatomy_verify.md`
- `doi_gate_verify.md`
- `zenodo_doi_status.md`
