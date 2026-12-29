# Private OAC Docker preview

Only use Deploy private OAC preview from reviewed protected main. This path cannot create a Space, change access, delete a file, upgrade compute, update a model or sign a production receipt. Keep the public deployment gate intact.

1. Complete independently approved containment. Require the exact authenticated private Docker Space and a reviewed main SHA. Confirm the owner entitlement, CPU Basic limit, old source variable and original Space head. If the source moved, stop and review the replacement.
2. Dispatch **inspect**. This validates the release evidence, Git history, card, entitlement, typed target, exact inventory and prior binding without changing content. Require a successful private job and PREFLIGHT_PASSED. A skipped job is insufficient.
3. Dispatch **deploy** with the same reviewed inputs. Require PRIVATE_CONTENT_VERIFIED. This is a one-time transition from the pinned old head. The Hub commit uses parent_commit. No catch-and-retry is permitted. A variable update is separate from the commit. Compare the old source immediately before changing it and verify the readback.
4. After an interruption, inspect the recorded child with owner access. Use **resume** only with its independently reviewed revision, unchanged source and observed variable value. It requires the entire exact file set and byte match before any binding change. It never repeats the upload. A failure does not permit republishing a prior public copy.
5. Run [private verification](oac-private-preview.md) with the separate Space-only reader, reviewed main revision and resulting Hub head. Require authenticated application success, expected anonymous denials and exact runtime equality. A content receipt alone cannot establish health or operational qualification.
