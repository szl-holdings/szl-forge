# Synthetic robot handoff review

Can a recording establish which request a remote session issued first? This local Python application replays a timestamped control log and command journal. Its dashboard marks the handoff, requests, acknowledgments and missing intervals. Its model estimates the probability that the recording contains enough evidence to identify that first request. A reviewer can inspect the evidence, the model output and their respective provenance in one response.

## Run the dashboard

Use Python 3.11 or 3.12. The application and training code use the standard library and the included SZL sources.

```sh
cd robotics-handoff
python -B app.py --host 127.0.0.1 --port 8793
```

Open [the dashboard](http://127.0.0.1:8793/) on the same machine. Load an example or paste a synthetic recording. A supported result identifies a unique earliest request and continuous command coverage up to it. An indeterminate result can follow a capture gap or tied timestamps. A covered interval with no remote request produces `none_recorded`. An acknowledgment records receipt of a request. Physical execution, operator identity and causation remain outside the available evidence.

| Endpoint | Result |
| --- | --- |
| `GET /` | Timeline, capture gaps, evidence finding, model score and receipt |
| `GET /validation` | Calibration chart, baseline comparison and downloadable evaluation reports |
| `GET /api/examples` | Available fixture names |
| `GET /api/examples/{name}` | Original JSON recording |
| `POST /api/review` | Replay finding, estimated support probability, input hash and review receipt for a JSON body |
| `GET /healthz` | Process liveness |
| `GET /readyz` | Checks a packaged example through replay, inference and receipt creation |

```sh
curl --fail --silent -H "Content-Type: application/json" --data-binary @fixtures/gap.json http://127.0.0.1:8793/api/review
```

## Model card

The binary target is whether the evidence supports the first-request claim. All eight logistic weights and the intercept start at zero. Forge's Ops Health v2 Newton/IRLS solver fits them with L2 regularization. Eight features describe the visible requests, timestamp ties, audit coverage, delays and receiver acknowledgments. The fit excludes record identifiers, request names, replay conclusions and labels from the feature vector.

The seeded simulator generates eight related recordings per underlying scenario. Splitting scenarios first keeps all variants together. The training partition contains 4,608 recordings from 576 scenarios. The validation partition contains 1,152 from 144 scenarios, and the held-out partition contains 1,920 from 240 scenarios. The exact normalized journal overlap across every pair of partitions is zero. Validation log loss selected L2 = 0.0001 from three candidates. The final fit converged in 11 Newton iterations. The checked-in model SHA-256 is `ed81623d1f20a264e31bf3196e136e8d914680fbb48a4071ed5644f5aad7ed7e`.

| Frozen-model evaluation | Recordings | Supported | Agreements at 0.5 | Brier score | Calibration error (ECE, 10 bins) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out scenarios, training simulator | 1,920 | 655 | 1,920 | 0.000611 | 0.019205 |
| Separately authored integer-clock simulator | 384 | 131 | 384 | 0.002361 | 0.024334 |

On the 1,920-recording holdout, the fixed training-prevalence baseline scored 0.225003 Brier and the request-visibility baseline scored 0.390625. Lower Brier scores mean the predicted probabilities were closer to their binary outcomes. The second simulator computes its own labels using integer event times and covers competing sessions, timestamp collisions and overlapping gaps. Reversing event storage order preserved all 384 replay findings. Both simulators model the same evidentiary rule, and several model features encode parts of that rule. Field accuracy, calibration on operator-generated logs, and performance under clock drift remain unmeasured.

The replay finding governs the review. In the [late-request example](fixtures/late.json), the journal continuously covers a four-second window. A handoff occurs at 1 ms and the only remote request occurs at 3,998 ms. The replay identifies that request, while the model assigns support a probability of 0.398. This targeted case was constructed after the evaluation, uses the frozen weights, and is outside the two reported aggregates. Evaluation to date uses synthetic data exclusively.

[Model weights](model.json) · [Training report and baselines](training_report.json) · [Second-generator report and case-level results](shift_report.json) · [Test case generator](cases.py) · [Independent generator and oracle](qualify_shift.py)

## SZL sources and receipts

| Component | Contribution |
| --- | --- |
| [Forge Ops Health v2](../ops-health/v2/research/lr.py) | Regularized logistic training with Newton steps, convergence checks and line search |
| [Handoff replay](replay.py) | Evidence derived from the declared clock, event sequence and gaps |
| [SZL Calibration](vendor/szl_calibration) | Brier score, log loss, AUROC, calibration error and reliability bins |
| [SZL Abstention Frontier](vendor/szl_abstention_frontier) | Coverage and error among positive claims at the 0.5 threshold |
| [SZL Khipu](vendor/szl_khipu/source.json) | Tests strict timestamp order for visible, session- and ID-matched request/acknowledgment pairs |
| [SZL Evidence Core](vendor/szl_evidence_core) | Canonical digests and a two-entry SHA3-256 receipt chain |

Khipu checked the same 384 frozen recordings. Of 610 matched request/acknowledgment pairs, 595 acknowledgments had a later timestamp and 15 shared the request's millisecond. None was earlier. There were 192 visible requests without a matching visible acknowledgment and eight visible acknowledgments without a matching visible request. The shared timestamp leaves the order within that millisecond unresolved. [Khipu timing report](ack_order_report.json)

The input entry binds the original bytes, canonical document and model. The review entry binds the replay summary and model probability. Identical bytes and model yield the same receipt head. The unsigned receipt allows an independent reader with a trusted copy of the head to check integrity. Its trust field is `UNSIGNED_HONEST`. [Source versions, Git blob IDs, SHA-256 digests and license files](vendor/szl_math_sources.json)

## Reproduce the evidence

From this directory, run the HTTP and mathematical contract tests, refit the model, qualify the rebuilt bytes and compare the results. The comparison tolerates small platform differences in floating-point arithmetic while checking corpus identity, categorical results and case assignments.

```sh
python -B -m unittest discover -v
python -B train.py --output-dir rebuilt
python -B qualify_shift.py --model rebuilt/model.json --output rebuilt/shift_report.json
python -B verify_rebuild.py --output-dir rebuilt
python -B qualify_ack_order.py --verify ack_order_report.json
```

The committed model can also be evaluated directly with `python -B qualify_shift.py`. For a human-readable offline replay of the original intact and gap fixtures, run `python -B replay.py`. The CI workflow repeats the fit and evidence checks on Linux and Windows.
