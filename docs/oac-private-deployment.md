# Private OAC Docker preview

Only use Deploy private OAC preview from reviewed protected main. This path cannot create a Space, change access, delete a file, upgrade compute, update a model or sign a production receipt. Keep the public deployment gate intact.

1. Complete independently approved containment. Require the exact authenticated private Docker Space and a reviewed main SHA. Confirm the owner entitlement, CPU Basic limit, old source variable and original Space head. If the source moved, stop and review the replacement.
2. Dispatch **inspect**. This validates the release evidence, Git history, card, entitlement, typed target, exact inventory and prior binding without changing content. Require a successful private job and PREFLIGHT_PASSED. A skipped job is insufficient.
3. Dispatch **deploy** with the same reviewed inputs. Require PRIVATE_CONTENT_VERIFIED. This is a one-time transition from the pinned old head. The Hub commit uses parent_commit. No catch-and-retry is permitted. A variable update is separate from the commit. Compare the old source immediately before changing it and verify the readback.
4. After an interruption, inspect the recorded child with owner access. Use **resume** only with its independently reviewed revision, unchanged source and observed variable value. It requires the entire exact file set and byte match before any binding change. It never repeats the upload. A failure does not permit republishing a prior public copy.
5. Run [private verification](oac-private-preview.md) with the separate Space-only reader, reviewed main revision and resulting Hub head. Require authenticated application success, expected anonymous denials and exact runtime equality. A content receipt alone cannot establish health or operational qualification.


## Private runtime after inactivity

CPU Basic can [sleep after inactivity](https://huggingface.co/docs/hub/spaces-gpus#set-a-custom-sleep-time).
An authorized visitor can open the private app. For an operator check, use
the exact protected main revision, reviewed private Hub parent and original
deployed source variable from the [deployment record](../publishing/oac-private-deployment.json).
These operations use the Hub only. They never change source, access, hardware,
storage or sleep settings.

1. Dispatch **inspect_runtime**. Require PRIVATE_RUNTIME_INVENTORY_VERIFIED.
   This validates the pinned deployment job, Git ancestry, unchanged package,
   every private Hub byte, the deployed source variable and CPU restrictions.
   A sleeping deployment can have no assigned container. Its package can be
   verified, but its application health is unknown.
2. Only with explicit operator approval for one normal start, dispatch
   **wake_sleeping** if the same deployment is still SLEEPING. A running
   deployment is left alone. A pause, build, conflicting revision, unapproved
   hardware or indeterminate state stops the operation. The owner restart
   API has no conditional start. A visitor arriving between the final check
   and the call could be interrupted. Never use this path as a keepalive.
3. Require PRIVATE_CPU_RUNNING after a start. If the outcome is uncertain,
   repeat **inspect_runtime** only. Never replay the start automatically.
   Full application verification still requires the dedicated Space reader
   and [verify_deployed](oac-private-preview.md). No publisher is sent to
   the application and no runtime state alone qualifies the service for use.

After an accepted start the Hub can expose intermediate metadata while it
allocates a container. Only the post-start wait observes those transitions.
It requires the original private revision to report RUNNING. It then checks
the separate runtime endpoint for the exact revision and CPU Basic settings
both before and after repeating the content comparison. Missing evidence
at the deadline or a contradictory observation fails the operation. A
read-only inspection can confirm a later recovery without another start.
