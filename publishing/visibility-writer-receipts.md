# Evidence for the December visibility action

The protected workflow applies only to the existing December 20 action and
rollback documents. Verify both against the named owner approval, confirm
the current policy still covers the complete list, and review the exact
main commit before dispatch. Stop when any target is missing. Never infer
a private state from a 401, 404 or absence from a listing.

## Prepare the owner receipt destination

The owner controls a dedicated RSA encryption certificate and retains its
private key outside GitHub. Supply only the public PEM certificate in the
repository variable `HF_VISIBILITY_RECEIPT_CERT_PEM`. Confirm the SHA-256
fingerprint of the DER certificate through the owner before dispatch.
Use 64 lowercase hexadecimal characters. Keep the private key off runners.
Test recovery with synthetic data before authorizing live work.

The dispatch requires the exact source revision, the certificate fingerprint
and a manually entered confirmation. These checks do not grant approval.
No public contracts change. Pull requests exercise mock Hub calls and a
disposable test recipient only.

## Check and recover evidence

The workflow checks the preflight receipt against the current policy, run,
actor and inventory. It seals and uploads preflight evidence before any
visibility mutation. New public targets are outside the approved scope.
The writer rechecks each candidate revision and its public state immediately
before requesting privacy. The settings service offers no atomic precondition
here. Postflight must verify all 386 targets, including those already private.

Only CMS envelopes for individual phase receipts belong in Actions artifacts.
The owner should retrieve them before the 30-day retention period expires,
compare the logged envelope digests and decrypt in restricted storage.
Use OpenSSL CMS with DER input, the matching owner certificate and private
key, and a new private output path. Never print the result to CI logs.
The offline test demonstrates an end-to-end recovery with a temporary key.

On any failed or interrupted apply, assume partial completion. Check the
sealed evidence and obtain a fresh authenticated inventory before any retry.
A missing or failed receipt blocks success. No automatic rollback or retry
is authorized. This workflow cannot establish production qualification.
