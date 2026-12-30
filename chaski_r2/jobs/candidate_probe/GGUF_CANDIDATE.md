# R2 candidate GGUF conversion launcher

**Review-only candidate. No conversion, model loading, test, publication or deployment was performed for this change.** The originally missing artifact is not recovered by this candidate. Do not substitute the candidate for it. This launcher is independent of A11oy implementation.

Candidate base: Qwen/Qwen3.5-0.8B at 2fc06364715b967f1860aea9cf38778875588b17. Candidate adapter: SZLHOLDINGS/chaski-r2 at 661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd. Candidate merge probe: Forge commit 4672786cbde1cdac60b21128df46065e2447b819. Proposed converter: llama.cpp b1b770d90d94cad9e9ea5b993bdbc383a522fb28. Its source registers the Qwen3.5 conditional architecture for both text and vision. Source inspection is not evidence this exact candidate converts or runs.

## Contract for a later owner-scheduled run

Use a dedicated Linux CPU environment with externally enforced network isolation and resource/time limits. Mount exclusively owned model and converter trees read-only; use a separate durable, empty 0700 output directory owned exclusively by the operator. The launcher does not provision, download, merge, publish or clean up. Offline environment variables are not a network firewall. Exclusive ownership and immutability must hold throughout, including ancestor paths: the upstream converter opens paths itself and the launcher cannot prevent races with another writer. Never point it at shared state. Partial outputs and logs remain after failure.

Stage a single model directory combining the merge probe's exact serialized model files with separately staged tokenizer and processor files. The probe only writes model files. The launcher requires config.json, tokenizer.json, tokenizer_config.json, preprocessor_config.json, and at least one safetensors file; the complete tree must match the pinned manifest. It checks every model file in the separately supplied, hash-pinned unsigned merge receipt and rejects additional safetensors not covered by that receipt. Tokenizer and processor provenance must be independently established. A matching unsigned receipt is not proof of provenance, independent execution, quality, or production readiness.

The merge diagnostic retains `receipt.pending` and `receipt.json` as two hard links to the same bytes. The launcher rejects hard-linked inputs, including the receipt. Stage a byte-for-byte copy of `receipt.json` as a new, exclusively created regular file with one link; verify its SHA-256 matches the original before using that copy as `--merge-receipt`. Preserve both original names.\n\nSupply a trusted UTF-8 JSON manifest and its separately conveyed SHA-256. No manifest, merged checkpoint, tokenizer, processor, or output hash is supplied by this change. The source and model inventories map relative file paths to lowercase SHA-256 for every regular file in each tree. Symlinks, hard-linked files and overlapping roots are rejected. The converter inventory must be independently derived from the named revision, with no Git metadata, bytecode caches or mutable files. A declared revision does not verify a Git checkout. The Python executable target hash and full installed distribution name/version map are checked; they do not pin all package bytes, shared libraries, OS, CPU or system dependencies. Independently preserve and attest the complete environment before claiming reproducibility. Distribution names use normalized lowercase names. Manifest schema:

```json
{
  "schema": "szl.r2-gguf-candidate-manifest/v1",
  "base": {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"},
  "adapter": {"repo": "SZLHOLDINGS/chaski-r2", "revision": "661f8ee9ff6ab8b11dda6e7a9d42c14d3124c6dd"},
  "llama_cpp_revision_declared": "b1b770d90d94cad9e9ea5b993bdbc383a522fb28",
  "merge_receipt_sha256": "<64 lowercase hex>",
  "model_files_sha256": {"config.json": "<64 lowercase hex>", "...": "<64 lowercase hex>"},
  "llama_files_sha256": {"convert_hf_to_gguf.py": "<64 lowercase hex>", "...": "<64 lowercase hex>"},
  "python_version": "<exact X.Y.Z>",
  "python_executable_sha256": "<64 lowercase hex>",
  "distributions": {"<normalized-name>": "<exact-version>"},
  "expected_outputs_sha256": {"text.gguf": null, "mmproj.gguf": null}
}
```

The ellipses are placeholders, not a usable manifest. On the first candidate run, both expected output hashes are null and the unsigned diagnostic receipt records measured SHA-256 values. Once separately reviewed, pin both values in a new manifest and provide its new trusted manifest hash to check a replay. No preexisting output hash or bit-for-bit reproducibility is asserted.

After review and separate scheduling, an operator may invoke:

```
python -B -s gguf_candidate.py --model-dir /absolute/staged-model \
  --llama-dir /absolute/pinned-llama-tree --merge-receipt /absolute/merge-receipt.json \
  --manifest /absolute/manifest.json --manifest-sha256 TRUSTED_SHA256 \
  --output-dir /absolute/empty-private-directory --timeout-seconds 7200
```

The launcher requests f16 text.gguf and mmproj.gguf via explicit --outfile and --mmproj options. It hashes inputs before and after, records observed output hashes, uses exclusive creation for logs and receipt, and leaves a separate unsigned diagnostic-receipt.json. It rejects nonempty output directories; output safety also relies on exclusive ownership because the converter opens output paths itself. Preflight failures may produce no receipt. Interruptions, killed processes or filesystem failures can leave incomplete outputs or receipt; never retry in the same directory. A successful conversion or matching replay does not validate GGUF metadata, loadability, multimodal inference, parity, quality, provenance, signing, release or production readiness. These need independent review and separately authorized work.
