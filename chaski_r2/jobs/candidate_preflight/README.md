# Chaski R2 candidate static preflight

This is an experimental, read-only check of a published adapter candidate. It does not recover the historical bake, load a model, merge weights, run inference or establish production readiness.

The pinned Forge adapter guard validates safetensors layouts. Adapter weights and configuration are checked against pinned SHA-256 digests. An optional base checkpoint check verifies its pinned SHA-256 and compares all 96 adapter pairs to corresponding base tensor dimensions. The base configuration digest is observed but not pinned by this program. Supplying a loader class states intent; the loader is not imported or exercised.

Run on an isolated Linux host with Python 3.10 or later. All paths must be absolute, symlink-free regular files. Supply the guard source whose digest matches the constant in the preflight.

```sh
python3 -B -I preflight.py --weights /path/to/adapter_model.safetensors \
  --adapter-config /path/to/adapter_config.json --base-config /path/to/config.json \
  --base-weights /path/to/model.safetensors --forge-guard /path/to/adapter_guard.py \
  --loader-class AutoModelForImageTextToText
```

Run synthetic tests remotely with `FORGE_GUARD=/absolute/path/to/adapter_guard.py python3 -B test_preflight.py`. All candidate validation remains static. Production and publication eligibility are always false.
