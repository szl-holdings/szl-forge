# THE FORGE UI CONTRACT (szl-command-lab as the frontend adapter)

**Status:** PROPOSE-ONLY spec (owner merge-gated). Closes the frontend_adapter gap declared in SZL-WIRING.json (classification PARTIAL, target WIRED).

## The contract
The szl-command-lab Space (already the estate exploration surface) becomes the forge's public UI contract:
- READ endpoints: the forge inventory (the families, the recipes, the runs), the run receipts (TRAINING_RECEIPT.json), the eval results (the TARIPIY floors), the FAILs (published).
- The honest labels everywhere: MEASURED / UNAVAILABLE / REPORTED; SYNTHETIC on simulated results; no unverified live-asset claims.
- The receipts-native pattern: every view carries its receipt links (the frontier-console pattern: fleet, receipts, models, proofs, governance on one honest page).
- WRITE: none from the public surface - the forge is commanded through the governed channels only (the one-writer doctrine).

## The wiring target
When this contract lands + the curriculum pipeline lands, SZL-WIRING.json moves PARTIAL -> WIRED (its own reviewed PR, owner merge-gated). Until then the manifest stays honestly PARTIAL.