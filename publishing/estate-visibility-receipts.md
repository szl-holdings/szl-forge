# Estate visibility receipts

Pull requests run offline contracts against synthetic inventories. The protected
main workflow collects all four namespaces with authentication. It checks page
coverage, row counts, kernel detail failures, revisions and metadata before it
accepts a visibility result. Empty or inconsistent evidence blocks a pass.

Only the aggregate receipt leaves the runner. It binds the policy and inventory
by SHA-256 and reports pending assets separately as public, private or unobserved.
Unobserved assets require investigation through the drift check. These counts
grant no new public contract and do not authorize the writer. For an exact list,
the designated owner must collect a fresh authenticated inventory in a restricted
environment and run the same checker without `--counts-only`. Keep that review
file private. Never use a historical count or an anonymous 404 as a write list.


## December 20 remediation

The protected audit also runs `--verify-private-batch` for the reviewed list.
A public row or an absent row blocks this check even while a review deadline
is open. Action and rollback must agree on all 386 unique targets and their
policy commit. A deliberate change to that scope requires reviewing the check
alongside the policy. This observation cannot grant or replay a write, verify
an earlier writer's identity, or replace authenticated postflight evidence.

At 00:09 UTC on December 26, 2026, a read-only check of four anonymous Hub
listings found the following explicit public flags. Each row was matched by
type and full repository name against the policy at `426dfaa5`. An absence
from the listing says nothing about whether an asset is private.

| Type | Public | In the privacy batch | Undeclared |
| --- | ---: | ---: | ---: |
| Model | 161 | 91 | 51 |
| Dataset | 165 | 146 | 13 |
| Space | 84 | 51 | 9 |
| Kernel | 14 | 1 | 0 |
| Total | 424 | 289 | 73 |

To reproduce the public observation, read the models, datasets, spaces and
kernels listings under `https://huggingface.co/api/` with `author=SZLHOLDINGS`,
`limit=1000` and `expand[]=private`. Follow any next page and count only rows
with an explicit false private flag. This historical observation must never
drive a writer. Use a fresh authenticated comparison for any decision.

## Investigating a hold

Compare `batch_unobserved_<type>`, `batch_public_<type>` and
`undeclared_public_<type>` in the aggregate receipt for model, dataset,
space and kernel. A name observed under another type cannot fill a gap.

Only the designated owner working in restricted storage should run
`--verify-private-batch` without `--counts-only`. A complete authenticated
collection then includes the exact `batch_unobserved_assets` and
`batch_public_assets` in the private receipt. Keep it off public logs,
tickets and CI artifacts. For missing entries, verify repository identity,
access scope and any rename with the owner. A missing row, a 404 or a
different asset type cannot prove privacy. These lists grant no permission
to write or to shrink the reviewed batch.
