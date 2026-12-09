# Cascade curriculum for the forge (LAP108O D5, Nemotron-Cascade absorb)

Nemotron-Cascade (arXiv 2512.13607, NVIDIA): sequential domain-wise RL
(SFT -> RLHF -> IF -> Math -> Code -> SWE), each stage with its own data,
verifier, and hyperparameters; later stages rarely degrade earlier domains
because RL resists catastrophic forgetting; a preference/RLHF pre-step boosts
later reasoning beyond preference optimization itself.

## Estate application at nano-LoRA scale
The forge's waves (train/dpo/eval) adopt CASCADE ORDERING, not RL reproduction:
sequential domain stages, each a separately receipted transition.

## Stage-transition protocol (mandatory for every wave)
1. Stage manifest BEFORE the run: data sha, verifier, budget, target domain,
   and the FULL battery of earlier domains that will be re-evaluated.
2. Evaluate the complete earlier-domain battery after EVERY stage. A stage that
   degrades any protected reference does not promote; the parent artifact is
   retained and the failed stage receipt is kept (no rerun-to-green).
3. Retention rule (frontier instance): if a stage B degrades factual_trap 1.0
   or control 0.875 achieved by stage A, retain stage A.
4. Preference pre-step: a DPO margin pass on paired decline-vs-advice before
   any domain-sharpening stage (machinery: szl-solvability-margins).
5. No net-score averaging may conceal a protected regression (mirror of the
   Nemotron-Cascade finding that forgetting resistance must be MEASURED per
   domain, not assumed).

## Frontier instantiation (r46 fold, adjudicated LAP108N, prepare-only)
- Stage A: general abstention consolidation (r20-lineage donor adapter).
- Stage B: authority_poison sharpening from the 14 LAP108L candidate pairs
  (sha df7e9400..., contamination-scanned CLEAN per the LAP108O receipt),
  folded into the sibling-recommended r46-ap-target-normalization design.
- Both stages evaluated on the locked v3 battery; execution belongs to the
  authorized frontier seat.
