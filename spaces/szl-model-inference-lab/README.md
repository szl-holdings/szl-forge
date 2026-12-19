---
title: Khipu Inference Lab
emoji: 🧪
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Bounded GGUF API with unsigned execution provenance.
models:
  - SZLHOLDINGS/SZL-Khipu-1.5B-GGUF
tags:
  - gguf
  - llama.cpp
  - cpu
  - provenance
  - bounded-inference
suggested_hardware: cpu-basic
startup_duration_timeout: 30m
---
# Khipu Inference Lab

Run one bounded CPU prompt against a pinned Khipu GGUF revision and inspect the model identity, source revision and output evidence.

| | |
|---|---|
| **Artifact** | Bounded GGUF inference demonstration (llama.cpp, CPU) |
| **Status** | Research use; output receipts are unsigned |
| **Organization** | [SZL Holdings](https://huggingface.co/SZLHOLDINGS) · [GitHub](https://github.com/szl-holdings) |

[Open the lab](https://szlholdings-szl-model-inference-lab.hf.space/) · [Model](https://huggingface.co/SZLHOLDINGS/SZL-Khipu-1.5B-GGUF) · [Source](https://github.com/szl-holdings/szl-forge) · [Pinned evidence](https://github.com/szl-holdings/szl-forge/blob/bed8adf0e91f1506b81c8c27def6c9ca5aa7655e/spaces/szl-model-inference-lab/README.md)

## Scope

Public, zero-secret, CPU-only. Serves one exact GGUF revision and does not qualify any other model artifact. Clinical status and accepted data types are not established; do not submit personal or clinical data.

## Before you use it

- The demonstration serves one exact GGUF revision and does not qualify other model artifacts.
- Output receipts are unsigned; transport availability, a provider request and inference readiness remain separate.

The parent model's recorded abstention result is 2/6 and it is not promoted.
