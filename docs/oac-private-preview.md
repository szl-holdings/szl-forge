# Private OAC preview verification

The public demo currently bundles files from both models. Restricting a model
repository alone cannot withdraw a public copy. Treat existing exposure and any
retained history as a separate owner decision.

This verifier only observes an already private deployment. It cannot deploy,
change access, start a missing service, or approve operational use. The public
publisher and its reviewed-parent check remain separate. A private preview
requires an approved private deployment and independently reviewed source.
Do not grant public redistribution to get a green check.

## Owner procedure

1. Confirm the exact protected Forge commit, the full private Space parent,
   the intended application hostname and both package versions. Verify the
   reader is dedicated to this Space and read-only. Supply it only through the
   protected OAC_SPACE_READ_TOKEN secret. The observer does not reuse model
   or publisher credentials. It cannot independently certify provider scopes.
2. After review and merge, dispatch OAC private preview verification from
   protected main using those exact revisions. The source must match the
   dispatch commit. Pull requests only run offline contracts.
3. Require a successful observation job and VERIFIED_PRIVATE_PREVIEW for
   that run. A skipped job or offline tests alone do not verify deployment.
   Preserve the run ID and both reviewed revisions in private release records.
   A changed source, Hub head or running commit needs a new observation.

The verifier compares the complete owned file inventory and exact bytes
against the reviewed source. It permits provider-managed .gitattributes.
It checks the private identity, runtime revision, CPU Basic configuration
and hardware restrictions three times. It requires anonymous denial on
four fixed routes before sending the dedicated reader to the application.
A redirect, unknown response, malformed output or missing evidence blocks
the result. All 14 checks use the live verifier, including independent
v1 and v2 expected scores and two synthetic extra-field refusals.
The two versions may legitimately return different scores.

Only aggregate counts are printed. No raw responses or private inventories
are uploaded by this observer. The result is a point-in-time synthetic
observation. It grants no publication, visibility change, device control,
clinical or production authority.
