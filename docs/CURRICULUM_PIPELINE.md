# THE CURRICULUM PIPELINE (C1-C19 -> forge recipes)

**Status:** PROPOSE-ONLY spec (owner merge-gated). Generalizes extend_curriculum.py from the ad-hoc khipu-v2 one-off into the systematic ingestion pipeline. The forge is the dojo execution engine.

## The pipeline
For each curriculum C1-C19:
1. INVENTORY: the curriculum's corpus manifest (source, license, provenance) - the LAP193 gates: license recorded, credential scan, contamination check, the 8 heldouts never touched.
2. RECIPE: the corpus becomes a forge recipe (the training/ + recipes/ pattern): the lesson format, the eval items, the ATTEMPT-receipt emission.
3. GATES: the reviewed pipeline (3-of-4 teachers) approves the recipe; the owner merge-gate applies to every recipe change.
4. RUN: the forge run carries TRAINING_RECEIPT.json (the pattern extends to every dojo run - the students' training receipted per run).
5. EVAL: the TARIPIY floor items run; FAILs published; the abstention scoring (UNAVAILABLE is honest, never punished into fabrication).

## The curriculum registry (the nineteen)
C1 puzzles (eval-only, the heldout wall) | C2 papers | C3 formulas | C4 Newton | C5 physics-ML | C6 materials | C7 quantum | C8 Quechua (HELD) | C9 student-choice (the ASK) | C10 doctrine | C11 the v21 thesis | C12 the model lineage | C13 religion/ancient-math/codices/meditation | C14 the frontier study | C15 physical AI | C16 the verticals | C17 the Vidal corpus | C18 the estate source (the 268 licensed repos, gated) | C19 the legacy flagships (a11oy, killinchu).

## The honest scope
This spec lands as propose-only; each recipe follows through its own reviewed PR; no recipe enters training unreviewed; no claims of completed ingestion until the runs are measured.