# Training Preflight (non-executing)

A preflight that cannot train, push, or write. It only READS and REJECTS.
A wave that has not passed preflight must not start.

Checks (all fail-closed, typed error codes):
1. PREFLIGHT_NON_LM_TARGET - the destination must not carry .npz fixture/kernel
   artifacts; a merged causal-LM checkpoint must never overwrite them
2. PREFLIGHT_TARGET_UNREADABLE / TARGET_MISMATCH - destination must resolve
   to exactly the requested identity
3. PREFLIGHT_MODEL_UNREADABLE / PIN_MISMATCH - student and teacher reads use
   the configured commit; the resolved sha must be that commit
4. PREFLIGHT_DATASET_UNREADABLE / NO_DATA / PIN_MISMATCH - the dataset read
   uses the configured commit, and that commit must contain data files
5. PREFLIGHT_METHOD_NOT_TRAINABLE - only qlora/lora16 run
6. PREFLIGHT_CONFIG_MISSING_FIELD - the wave config must be complete

The shared launch contract in `training/launch_contract.py` runs before any Hub
read. A rejected config does not need `HF_TOKEN` and does not open a Hub client.
Student, teacher, and dataset Hub reads pass the configured commit as
`revision`. A moved default branch is not accepted in place of that commit.
Run: python preflight.py --config path/to/wave.json
`training/w30/distill-r2.blocked.json` is rejected by that contract.
Unit tests use fake Hub clients - no network, no GPU, no writes.

For each student, teacher and dataset the returned ID and commit must both
match. A missing destination ID is a mismatch. The target file inventory is
read at the observed target commit, recorded as `target.revision`. An absent
or mutable target revision fails with `PREFLIGHT_TARGET_PIN_MISMATCH`.
Non-empty targets require config.json. Known dataset metadata files alone
do not count as data.

`PREFLIGHT_MODEL_NO_WEIGHTS` and `PREFLIGHT_TEACHER_NO_WEIGHTS` reject a
missing or unsupported weight listing. Accepted layouts include standard
Transformers single files, numbered shards with an index and all positions,
and PEFT adapters with their configuration. Full models, shards and legacy .bin files receive filename checks only.

## Root adapter integrity

For a student or teacher with a root `adapter_model.safetensors`, preflight
requires exactly one such file and one root `adapter_config.json`. This
applies even if a full model is also listed. The Hub metadata at the configured
commit must supply the LFS SHA-256 and matching positive file and LFS lengths.
Preflight streams the file at the same commit using HfFileSystem with caching
disabled. The response must match both the advertised size and digest. Tensor
byte ranges must cover the entire body without gaps, overlaps or extra data.

A successful check records `adapter.path`, `adapter.bytes`, `adapter.sha256`
and `adapter.tensors` inside the corresponding model pin. A missing or
invalid adapter stream or unsupported layout raises
`PREFLIGHT_MODEL_ADAPTER_INTEGRITY` or `PREFLIGHT_TEACHER_ADAPTER_INTEGRITY`.
An incomplete weight listing can fail earlier.

Allow up to 1 GiB of network reads per adapter plus metadata and one EOF
probe. Headers are limited to 8 MiB. The supported subset uses F32, F16
or BF16 with one to eight positive dimensions. No model code is imported.
The check does not validate adapter names or values, application to the
base model, training rights, model quality or deployment readiness.

## Direct training entry points

After local admission and credential checks, `train_wave.py` verifies the
student at its exact Hub revision before dense, Nemotron or Qwen3.5 dispatch.
`dpo_wave.py` does the same for a Hub model after admitting the preference
corpus. A local DPO model keeps its existing file and SHA-256 checks.

Ship the training directory with `launch_contract.py`, `trainer_compat.py`
and the matching `preflight/` sources. Missing or outdated student checks
stop the launch. Provider errors are reported by code. A previous preflight
report cannot skip this read, so budget for a second stream on adapter runs.
Local-only output still requires Hub access for Hub inputs.

This guard checks the student only. Run the full preflight separately for
the other pins and destination. Full checkpoints, shards and legacy binary
weights get a listing check only. The loader fetches its own inputs and can
use a local cache. This check cannot attest the bytes a loader consumes or
authorize training, publishing or deployment.
