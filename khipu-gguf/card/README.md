---
license: apache-2.0
language: [en]
base_model: SZLHOLDINGS/SZL-Khipu-1.5B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: llama.cpp
tags: [gguf, llama.cpp, research, proposal-only, retrieval]
---
# Khipu 1.5B · GGUF

![Khipu GGUF research release with dated Hub demand and the parent model’s 2/6 abstention result](https://raw.githubusercontent.com/szl-holdings/szl-forge/main/khipu-gguf/card/holo-banner.svg)

GGUF quantizations of Khipu 1.5B for research on retrieval-plan proposals over controller-supplied handles.

| | |
|---|---|
| **Artifact** | GGUF quantizations (F16, Q8_0, Q5_K_M, Q4_K_M) |
| **Status** | Research only · promotion blocked (abstention 2/6) · proposal-only |
| **Organization** | [SZL Holdings](https://huggingface.co/SZLHOLDINGS) · [GitHub](https://github.com/szl-holdings) |

[Try in Inference Lab](https://huggingface.co/spaces/SZLHOLDINGS/szl-model-inference-lab) · [Source](https://github.com/szl-holdings/szl-forge/tree/main/khipu-gguf) · [Pinned evidence](https://github.com/szl-holdings/szl-forge/blob/2b4d7a0f69e68d60cb0f35f09c9bac837d66acdc/khipu-gguf/card/README.md)

## Model summary

| | |
|---|---|
| Base model | SZLHOLDINGS/SZL-Khipu-1.5B |
| Relation | Quantized |
| Runtime | llama.cpp |
| Intended use | Research on proposal-only retrieval planning; a controller keeps authorization, execution and signing |
| Out of scope | Autonomous action, production deployment, any decision without a controller |

## Before you use it

- Proposal-only use. The controller retains authorization, execution, and trusted receipt signing.
- The parent model's recorded abstention result remains 2/6; quantization does not clear that release blocker.
- Select and verify an exact GGUF revision and compatible runtime. No comparative post-quantization quality or runtime-memory result is established.

## Run it (research only)

Quant menu (bytes recorded in the evidence table below; no quality or speed ranking is claimed):

| File | Recorded bytes |
|---|---:|
| F16 | 3093668768 |
| Q8_0 | 1646572448 |
| Q5_K_M | 1125049760 |
| Q4_K_M | 986047904 |

llama.cpp (pin an exact revision; hash-check before use):

```bash
hf download SZLHOLDINGS/SZL-Khipu-1.5B-GGUF \
  SZL-Khipu-1.5B-Q4_K_M.gguf \
  --revision 7c39154b22ccb5e2151b4dd53e0d36965dfbc920 \
  --local-dir .
sha256sum -c <<'EOF'
13c1a1993063e1dff92f7413ccf48eaca6d48efc8801ae9af35961ae3396623a  SZL-Khipu-1.5B-Q4_K_M.gguf
EOF
llama-cli -m SZL-Khipu-1.5B-Q4_K_M.gguf -cnv
```

Ollama (full honest CPU recipe in [szl-serve](https://github.com/szl-holdings/szl-serve)). The Modelfile must point at the digest-verified Q4_K_M file downloaded from the pinned revision above; never import an unverified download:

```bash
# prerequisite: the pinned-revision download plus the sha256sum check from
# the llama.cpp recipe above must have produced ./SZL-Khipu-1.5B-Q4_K_M.gguf
printf 'FROM ./SZL-Khipu-1.5B-Q4_K_M.gguf\n' > Modelfile
ollama create szl-khipu-1.5b -f Modelfile
ollama run szl-khipu-1.5b
```

Commands are illustrative and were not executed in this card review. Validate every output against the prompt contract (query plus candidate handles in, NAVIGATE or ABSTAIN plan out) and validate handle membership independently. The controller retains access, approval and execution authority.

## Evaluation

No post-quantization quality or speed comparison is published. The parent model's recorded abstention result is 2/6; see [model-eval-receipts](https://huggingface.co/datasets/SZLHOLDINGS/model-eval-receipts).

## License

Apache-2.0.
