---
license: apache-2.0
task_categories:
  - tabular-classification
tags:
  - operations
  - observability
  - synthetic
  - transport-health
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/validation.jsonl
      - split: test
        path: data/test.jsonl
---

<!-- SZL-ESTATE-CARD:v2:START -->
<p align="center"><a href="https://a-11-oy.com/"><img src="https://huggingface.co/spaces/SZLHOLDINGS/README/resolve/main/assets/estate-banner-v2.svg" alt="SZL Holdings — governed, receipted, verifiable" width="100%"></a></p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub](https://github.com/szl-holdings) · [HF org](https://huggingface.co/SZLHOLDINGS)
<!-- SZL-ESTATE-CARD:v2:END -->


# OAC Clinical Transport Observability — Synthetic
<!-- HOLO3D:v1 -->
## SZL Holo-Stats 3D

![SZL Holo-Stats 3D](assets/holo_stats_3d.svg)

*Live hub metrics, isometric holo render, geometrically non-overlapping, 2026-11-26T23:14Z. Receipts: SZLHOLDINGS/wave-logs mesh/2026-11-26/ouroboros/holo3d-cards/*

<p align="center"><img src="https://huggingface.co/datasets/SZLHOLDINGS/oac-clinical-transport-observability-synthetic/resolve/main/holo/banner.svg" alt="SZL Holo Banner"></p>


This dataset contains 1,200 fixed-seed, **entirely synthetic operational
transport-health examples** for the companion OAC System Health v1 model.
It contains no records collected from a patient, laboratory, analyzer,
instrument, LIS, EHR, network, or health-care site.

Companion model: [OAC System Health v1](https://huggingface.co/SZLHOLDINGS/oac-system-health-v1).
Canonical source: [szl-forge clinical gateway](https://github.com/szl-holdings/szl-forge/tree/main/clinical-gateway).

## Data boundary

The closed schema contains only eight bounded operational counters/flags and a
synthetic `operator_attention_required` label. It contains no PHI, personal
identifiers, patient/order/specimen fields, assay data, observations, diagnostic
content, result values, raw HL7, or FHIR resources.

This dataset is unsuitable for medicine, diagnosis, prognosis, treatment,
triage, result interpretation, autoverification, result release, device control,
or claims about real-world performance. It must not be joined with patient or
clinical data.

## Splits

| Split | Rows | Role |
| --- | ---: | --- |
| train | 768 | Fit logistic-regression weights |
| validation | 192 | Select the advisory threshold |
| test | 240 | Synthetic held-out implementation check |

Each JSONL row has this shape:

```json
{
  "features": {
    "configuration_valid": 1,
    "consecutive_failures": 0,
    "ledger_integrity_ok": 1,
    "listener_running": 1,
    "peer_allowlist_configured": 1,
    "queue_utilization": 0.12,
    "seconds_since_last_success": 14.0,
    "tls_enabled": 1
  },
  "label": {"operator_attention_required": false},
  "sample_id": "train-000000",
  "schema": "szl-oac/transport-health-observation/v1",
  "synthetic": true
}
```

`schema.json` is a closed JSON Schema. `dataset_receipt.json` records the fixed
seed, row counts, generator hash, schema hash, and SHA-256 for every split.

## Reproduction

`training_source_snapshot.py` is the exact generator/trainer source snapshot
used for the published artifacts. It is included for inspection and hashing;
its canonical source-tree layout also requires `src/oac_operational_health.py`.
Clone the source repository and run:

```bash
git clone https://github.com/szl-holdings/szl-forge.git
cd szl-forge/clinical-gateway
python -I -B tools/train_operational_health_model.py --verify
```

The generator uses Python's standard library only. Synthetic labels are sampled
from a documented operational risk function under a fixed pseudorandom seed;
they are generated targets, not human annotations or ground truth about a real
system.

## License

Apache-2.0. See `LICENSE`.

## Card completeness (2026-11-12)

This section adds required card sections the card above did not have. It states only what files in this repository and the estate's own receipt datasets show; nothing here is a new result.

### Provenance

- A `dataset_receipt.json` file in this repository records how the data was produced; it is not restated here.


---

## SZL estate showcase card

# oac clinical transport observability synthetic

A receipt-bearing dataset of the [SZL Holdings](https://huggingface.co/SZLHOLDINGS) estate: every artifact family carries its dated audit and source links.

- **Repo:** [SZLHOLDINGS/oac-clinical-transport-observability-synthetic](https://huggingface.co/SZLHOLDINGS/oac-clinical-transport-observability-synthetic)
- **Canonical source:** https://github.com/szl-holdings (org)

<p><img src="assets/szl-card/mesh-receipts.svg" alt="Receipt families" width="720" /></p>

<!-- szl:showcase-card v1 generated 2026-11-20T05:39:07Z by szl-holdings/estate-cards weaver v0.1.0 -->

<sub>Generated by the [estate-cards weaver](https://github.com/szl-holdings/estate-cards) (stdlib Python, deterministic SVG, KANCHAY palette). Numbers labeled MEASURED/REPORTED/UNKNOWN with capture time 2026-11-20T05:39:07Z UTC; verify at source. Card id 640bc0a81a19ebf2.</sub>


## Receipts

Estate dataset showcase stamp 2026-11-25 (measured; no fabrication).
- Dataset revision at stamp: a43b5e38edb9
- Receipt artifacts in this dataset:
  - [assets/szl-card/mesh-receipts.svg](https://huggingface.co/datasets/SZLHOLDINGS/oac-clinical-transport-observability-synthetic/blob/a43b5e38edb91cb6cbc75c0ecb95eec0e2443a78/assets/szl-card/mesh-receipts.svg)
  - [dataset_receipt.json](https://huggingface.co/datasets/SZLHOLDINGS/oac-clinical-transport-observability-synthetic/blob/a43b5e38edb91cb6cbc75c0ecb95eec0e2443a78/dataset_receipt.json)
- Estate receipts ledger: [wave-logs](https://huggingface.co/datasets/SZLHOLDINGS/wave-logs)
- Source: [szl-holdings](https://github.com/szl-holdings)
<!-- SZL-DATASET-RECEIPTS-SHOWCASE-20261125 -->

---
Governance: SZLHOLDINGS estate asset, provenance-governed (measured truth doctrine).

## Personal data statement
- This card does not certify the absence of personal data in the files; treat contents as unvetted for PII.
- Personal contact details are redacted from this card. If you find personal data in this dataset, report it to the owner (GitHub @stephenlutar2-hash) and it will be removed.

