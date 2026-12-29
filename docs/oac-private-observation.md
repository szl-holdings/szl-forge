# Private v1 verification and publication boundaries

The v1 model stays private. A private observation can establish what a reviewer saw at a specific revision. It gives the public publisher no authority over a private repository. The operating thresholds, clinical authorization, device commands and ACK handling are outside this workflow.

## Evidence path

1. An operator reviews the exact candidate commit, the target branch, and the separately pinned v1 file inventory. The [observer](https://github.com/szl-holdings/szl-forge/pull/937) must be independently reviewed on protected main. Its only Hub credential is a fine-grained reader limited to the v1 model. Store it as `OAC_V1_READ_TOKEN` under the owner's existing secret controls. Never put it in a PR, command argument or receipt.
2. Dispatch **Observe the private OAC v1 package** on current protected main with the open same-repository PR number and its full head SHA. The observer checks GitHub identity at both ends. It reads the six owned files at one private Hub revision and confirms the branch still names that revision. It compares the full inventory including Hub metadata. It does not check out the PR, run its code, infer from the model or download any dataset row.
3. The signer, on a separate hosted runner, receives only a digest. The statement binds the repository, PR number, candidate and main SHAs, the fixed inventory digest and a five-minute UTC window. The verifier accepts only the current or immediately preceding window. GitHub must verify the protected workflow identity, issuer, both source and signer revisions, predicate, subject digest and timestamp evidence.
4. Re-run the failed **Verify OAC publisher contracts and dry-run every profile** job on the same PR revision during that window. A changed main or PR head requires a new event bound to the new revisions and a new observation. The candidate must independently reproduce the signed inventory digest and pass the existing byte checks. Loss of anonymous access alone proves nothing.
5. A stale, missing or invalid attestation must fail. If any file or the parent changes, re-inspect every file and submit updated evidence for review. Never substitute the latest observed SHA for a reviewed parent.

## Protected main inspection

Dispatch **Publish OAC Hub packages** on protected main with `publish=false`.
The v1 model alone can retry an unavailable anonymous read with the
repository-scoped `OAC_V1_READ_TOKEN` reader. The dry run still checks the
reviewed parent, file inventory, bytes and unchanged head. Authenticated
reports redact private details. Missing or insufficient access leaves the
check blocked. Both public profiles still run and report their own results.

PRs continue to require the signed observation above for an inaccessible v1
model. The release preflight runs anonymously. The reader cannot authorize
publication, and the verification step receives no publisher credential.

## What each outcome permits

| Result | Meaning |
| --- | --- |
| Signed observation | Read-only comparison at a private snapshot. No release, visibility or site decision. |
| Dataset NO_CHANGE | Exact staged file parity. A duplicate metadata header can still block the writer. |
| Model DELTA | Only the exact reviewed card difference is eligible for review. |
| Public release preflight | Every target must satisfy its identity, reviewed bytes and parent checks before any writer starts. A later race can still interrupt a multi-repository release. |
| Publication | The protected writers independently repeat their checks, use the per-target lock and parent condition, and read back the resulting files. |
| Production readiness | Requires separate, approved evaluation, site acceptance, recovery and operator evidence. |

## Dataset repair

At [dataset revision `489c8bbb`](https://huggingface.co/datasets/SZLHOLDINGS/oac-clinical-transport-observability-synthetic/tree/489c8bbbedcaafbc08c9b95daf41104abdd1edab), the evidence tag, license, split definitions and original tags share a single metadata header. A pinned comparison against `4a3caf018b53d6136a55f41a618cee7c463cb23d` found only the README changed. See the [reviewed file digests](oac-v1-dataset-holo-adoption-2026-11-30.json) for the base, live files and both existing rotation paths. The expected Hub write set is empty.

`python -m tools.prepare_oac_dataset_card` emits the verified card on stdout. It accepts only the original snapshot or the exact corrected bytes. It performs no network access and changes no source file. The dataset writer still cannot replace the README.

## Public v2 card

The snapshot at `bfd93a12` includes the owner's card-only classification, audit tags and LAP282 disclaimer. The reviewed source now preserves the tags and both notices. The live card and proposed card remain distinct until a separately authorized publication. Never make v1 public to satisfy the public release workflow.

## Private v1 draft review

Run Review private OAC v1 card from protected main with the inspected Forge and private Hub revisions. Inspect is read-only. The propose action requires that same inspection with the dedicated reader in a separate job before the scoped publisher checks the entire package again. Only the v1 README can be proposed, as a private pull request based on the pinned parent. It cannot merge or replace the live v1 card. The workflow checks the child tree and the unchanged main revision. No private card content or discussion URL is printed.

A pre-existing review, changed identity, moved parent, missing file or changed file outside the reviewed scope halts the operation. After any interruption inspect the existing private review rather than retrying. Hub review creation uses the parent as its base. A release still needs separate owner approval, atomic parent enforcement, post-write verification and independent review of replacement evidence for the protected observer.

## Independent checks

GitHub documents [artifact attestation verification](https://cli.github.com/manual/gh_attestation_verify). Hugging Face describes [fine-grained access tokens](https://huggingface.co/docs/hub/security-tokens). Neither a signature on an observation nor a synthetic threshold study supplies site authorization.
