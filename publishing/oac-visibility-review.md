# Reviewing the OAC Space and its bundled files

Run the projection next to a fresh protected inventory, in an owner-controlled
private directory on POSIX. Keep both files out of public logs and artifacts.

```sh
python -I -B scripts/review_oac_visibility.py --manifest "$INVENTORY" --output "$NEW_OWNER_FILE"
```

The command requires complete token-visible coverage, checks the original
action and rollback together and writes a new 0600 report. A missing typed row
stays unobserved even if another repository shares its name. Verify freshness
and the four digests against the original protected run. The projection cannot
authenticate its input, authorize a release or serve as input to the bulk writer.

The Docker preview copies both models. Making a model repository private
cannot remove copies already in the Space or its history. The dataset reference
provides provenance. The Docker image does not include the dataset rows.

The public workflow checks source policy and the private batch before
requesting a credential. This conservative check covers the current two-model
image. Do not open a private model to unblock a Space. With a private model,
use an independently reviewed private deployment or remove its files from a
separately reviewed public build and update the source checks and tests.
Reconcile any public exception with the policy, action and rollback together.

An authorized rollout still requires the reviewed Hub parent, exact source
revision and live verifier including /health, /readyz and both scorers.
A loopback test cannot establish a hosted deployment.
