# Queue priority on simulated transport telemetry

This offline experiment asks whether a priority ranking can separate queue load from additional faults. The published score and 0.16 decision continue unchanged. No clinical action, message acknowledgment, routing or display behavior is connected to this tool.

## Protocol fixed before evaluation

The five scenarios come from the existing verified simulator. Each starts with fresh independent pseudorandom streams for fitting, calibration and evaluation. Each stream produces 1,000 rows. There are 6 fitting, 8 calibration and 20 evaluation streams per scenario. The experiment uses 30,000 development examples for fitting, 40,000 for calibration and 100,000 for evaluation. No previously published test rows are used. The labels are samples from a simulator, so the results cannot establish site performance.

Fit logistic regression by regularized Newton iteration on normalized features and sampled labels. Compare the original decision, a global cutoff on the original score, a refit with a global cutoff and a priority rule on the refitted linear score. For the last rule, consider retaining 5% to 100% of the fitted positive queue coefficient in steps of five percentage points. The score remains monotone in queue load. Listener failure, invalid configuration or a ledger failure always gets priority under both refitted rules. For each rule choose a common cutoff from the lower 17.5th percentile of positive scores in each scenario, taking the minimum. Ties count as priority. The calibration budget is conservative because it does not credit the three hard overrides.

Reject any candidate exceeding 17.5% missed positives or 85% priority workload in any calibration scenario, or flagging even the cleanest possible full queue. Among survivors minimize the worst scenario false-positive rate, then total workload, then prefer a larger queue coefficient. If none passes, stop before evaluation. The refitted priority value is a ranking statistic, not a calibrated probability.

Use a fixed seed bootstrap over independent evaluation streams with 1,000 draws per estimate. Report the 2.5th and 97.5th percentiles. For an exploratory pass require upper bounds of 20% missed positives and 85% priority workload per scenario. Separately require at least 100 positives and negatives and an upper workload bound below 95% in each saturated queue band, including exactly full queues. Counts are true positives, false positives, true negatives and false negatives in that order. Examine misses by band even when the workload check passes.

These are experimental screening limits chosen for this study. No operational limit or authorization is implied. The intervals are descriptive and are not simultaneous confidence bounds. Independent evaluation on authorized operational data remains required.

## Reproduce

From the clinical-gateway directory with a new output path, run `python -I -B tools/study_queue_priority.py --output queue-study.json`. The script verifies source digests, accepts no user records, makes no network calls, and writes one research report. The normal service and release tooling do not import it.
