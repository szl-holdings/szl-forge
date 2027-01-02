# Protecting existing Chaski model cards

The Chaski publisher manages `README.md`, `holo-banner.svg` and
`szl-source-binding.json` for one profile at a time. Files outside this
set remain outside the publisher's authority. The existing Hub parent
check protects against concurrent writers. An earlier edit is already
part of that parent, so the publisher checks the old content as well.

## How the publisher decides

| State at the inspected Hub commit | Action |
| --- | --- |
| None of the three paths exist | Keep the existing first-publication behavior. |
| Some paths are missing | Stop for review. |
| All three paths exactly match the candidate | Recheck the Hub parent and return without writing. |
| A replacement is proposed | Require a canonical prior binding for this profile and compare both old assets with the corresponding public Forge files at its full commit ID. |

A timeout, missing source, unexpected response or content mismatch
stops the replacement before a commit is attempted. The two reads use
the public Forge repository and fixed profile paths. They use no Hub
credential. Each read has a ten-second socket timeout and a 100,000-byte
limit. The normal offline dry run skips provider and history lookups.

The comparison checks consistency with the declared revision. It cannot
attest who approved that revision, establish a signed history or distinguish
a completely removed set of files from a first publication. Existing
release controls and the expected-parent write still apply.

## Reconciling a difference

1. Keep the exact Hub parent and the three current files for review. Compare
   both assets with the recorded Forge source and the proposed replacement.
2. Resolve editorial changes in the canonical source. Keep adverse evidence
   and review any change to provenance, loader guidance or qualification.
3. If a separate reconciliation is authorized, bind that approval to the
   repository, inspected parent, observed bytes and proposed bytes. A new
   parent requires a fresh comparison. The automated publisher has no
   override for drift.
4. Read back all three files at the resulting immutable Hub revision.
   Card publication grants no permission to train or promote a model.

## Offline regression tests

Run `python -m pytest -q tests/test_card_publisher_concurrency.py tests/test_publish_chaski_card.py`
in the project test environment. The synthetic provider covers edits before
the initial read, partial cards, a coordinated card and binding change,
unavailable historical sources, concurrent writers and exact no-ops.
