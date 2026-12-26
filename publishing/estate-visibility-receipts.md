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

