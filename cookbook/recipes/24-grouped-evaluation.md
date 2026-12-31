# 24 - Reproducible grouped evaluation

**Evidence state: SIMULATED.** This deterministic CPU experiment uses synthetic data only. It neither fine-tunes a language model nor qualifies a deployment.

Repeated observations from a common generator can exaggerate row-wise validation. Define the independent observation unit before selecting the holdout; freeze its assignment and source identity.

## Reproduce

From the Forge root, using Python 3.11+ and the standard library:

```sh
python cookbook/recipes/24-grouped-evaluation.py
python -O cookbook/recipes/24-grouped-evaluation.py
```

The two JSON outputs must match in the same environment. No downloads, weights, external services or credentials are needed.

The fixture has 192 observations (24 groups, eight observations per group). A group-average reference predictor is compared with a global-average baseline.

| Split | Shared groups | Predictor RMSE | Baseline RMSE |
|---|---:|---:|---:|
| Row-wise | 24 | 0.21666667 | 8.43511180 |
| Group fold 0 | 0 | 9.00249097 | 9.00249097 |
| Group fold 1 | 0 | 8.18427417 | 8.18427417 |
| Group fold 2 | 0 | 9.00249097 | 9.00249097 |

The apparent advantage disappears on unseen groups. Synthetic offsets deliberately produce this behavior; these values are not estimates of model performance or evidence of semantic independence.

## Training lifecycle and showcase

Keep the existing Forge release authority.

| Stage | Evidence required |
|---|---|
| Pre-training | Exact model, tokenizer and corpus revisions; rights; declared independent group identity; frozen split, baseline and resource budget; contamination review |
| Training | Approved run manifest, hardware and software versions, settings, seed, actual logs, checkpoints and restart evidence |
| Post-training | Identical frozen baseline/candidate evaluation, group and family outcomes, uncertainty, negative controls and independent review |
| Artifact/card | Existing Model BOM, run manifest, evaluation and publication record; generated card; immutable artifact revision |
| Frontend/backend | Read-only projection of those same evidence identifiers and statuses; verify deployed source binding and runtime separately |
| Publication | Explicit scoped approval, rights and visibility review, exact source-to-artifact parity; no unevaluated metrics |

Reuse the [contamination gate](../../tools/contamination_gate.py) (lexical and source grouping, not proof of semantic independence), [cascade curriculum](../../docs/cascade_curriculum.md) and [CI model-card template](../../cards/model-card.md.tmpl). A missing input or result remains unavailable; synthetic remains simulated. The UI does not confer qualification.

GitHub owns recipe source. Hugging Face cards can link the approved exact source commit and immutable evidence artifact; the existing docs site may link it after separate review. Willay and Quartet can verify compatible typed evidence through later scoped integration. This recipe does not execute either runtime.

## Research references

- [Lee et al., Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499).
- [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html).
- [EleutherAI evaluation task configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md).
- [MLCommons training rules](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc).
- [Hugging Face model cards](https://huggingface.co/docs/hub/model-cards).

References inform the recipe; this is independent synthetic work, not an MLPerf submission or endorsement.
