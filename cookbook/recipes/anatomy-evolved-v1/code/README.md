# SZL Holdings — Anatomy Evolved v1

**Branch:** `anatomy-evolved-v1`  
**Author:** Stephen P. Lutar Jr., SZL Holdings  
**ORCID:** 0009-0001-0110-4173  
**Thesis DOI:** [10.5281/zenodo.20195368](https://doi.org/10.5281/zenodo.20195368)  
**arXiv integration:** [2605.06734](https://arxiv.org/abs/2605.06734) (Gated QKAN-FWP)

## What this is

This repository contains the evolved SZL anatomy: 8 organs (a11oy, amaru, sentra, terra, vessels,
counsel, carlota-jo, lutar-lean) running on the ouroboros 8-stage runtime, upgraded with:

- Bohr complementarity engine (12 frame-pairs, dual-frame verdicts always)
- DARUAN single-qubit activations (arXiv:2605.06734) in a11oy policy head
- QKAN-FWP sequence model (12.5k params) in amaru memory organ
- DSS Dual-Spirit 14-attribute classifier (1QS III:13–IV:26)
- KS-18 contextuality witness (Kochen-Specker 1967)
- POVM verdict semantics (not projective)
- 364-day Enoch calendar + 6-year Mishmarot rotation (terra)
- Raz Nihyeh shell-depth opacity scoring (vessels)
- Pesher formula renderer (counsel)
- Doctrine ban-list guard (carlota-jo)
- 13 Lean 4 formal theorems (lutar-lean)

## Doctrine ban-list

The following tokens are **permanently banned** — carlota-jo scans all output:
- AlloyScape
- Glass Wing / Glasswing
- Mythos
- Stephen Paul (use "Stephen P." only)

## Quick start

Run these commands from this directory with Node 20 or newer.

```bash
npm ci
npm run doctrine-check
npm run test:smoke
npm test
```

The doctrine check scans the recipe TypeScript sources except the guard that declares the terms. It also checks every term against the guard as a negative control. The smoke command type-checks the source and compiles the test fixtures before executing them. The full test command also runs the KS-18 structure and rotation-unitarity checks.

On Node 24 or newer, run `node --test tests/receipt-fixtures.test.mjs` to check the calendar, density-matrix probabilities and observation updates directly from source. This directory contains Lean source examples only. A full Lean project and its build are separate from these recipe tests.

## Sources

- arXiv:2605.06734 — https://arxiv.org/abs/2605.06734
- 1 Enoch (Charles 1917) — https://www.sacred-texts.com/bib/boe/
- DSS 1QS Community Rule — https://ccat.sas.upenn.edu/rak/courses/225/texts/1QS(CommunityRule)
- Bohr (1928) — *Nature* 121:580–590
- NIST FIPS 203/204/205 — https://csrc.nist.gov/projects/post-quantum-cryptography
- All 17 Zenodo DOIs: see Part 0.4 of replit_anatomy_evolved_payload.md
