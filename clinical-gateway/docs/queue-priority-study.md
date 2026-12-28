# Queue priority on simulated transport telemetry

This offline experiment asks whether a priority ranking can separate queue load from additional faults. The published score and 0.16 decision continue unchanged. No clinical action, message acknowledgment, routing or display behavior is connected to this tool.

## Protocol fixed before evaluation

The five scenarios come from the existing verified simulator. Each starts with fresh independent pseudorandom streams for fitting, calibration and evaluation. Each stream produces 1,000 rows. There are 6 fitting, 8 calibration and 20 evaluation streams per scenario. The experiment uses 30,000 development examples for fitting, 40,000 for calibration and 100,000 for evaluation. No previously published test rows are used. The labels are samples from a simulator, so the results cannot establish site performance.

Fit logistic regression by regularized Newton iteration on normalized features and sampled labels. Compare the original decision, a global cutoff on the original score, a refit with a global cutoff and a priority rule on the refitted linear score. The first development design tested 20 positive linear queue weights. None cleared the calibration checks and the program stopped before reading evaluation seeds. A development-only comparison showed that even the smallest weight marked 96.2% of saturated cases. No evaluation rows were used to revise the design.

In the revised candidate, cap the direct load term at a knee in {0.10, 0.15, 0.20, 0.225, 0.25, 0.275, 0.30}. Multiply normalized time since last success by `floor + (1 - floor) * load`, with floor in {0.10, 0.25, 0.50, 0.75, 0.90}. Both fitted coefficients must be positive. The resulting priority remains nondecreasing in load and outage duration. At full load the full time term applies. Listener failure, invalid configuration or a ledger failure always gets priority under both refitted rules. For each rule choose a common cutoff from the lower 17.5th percentile of positive scores in each scenario, taking the minimum. The candidate cutoff also respects a stricter 16% calibration miss limit in each saturated queue band. Ties count as priority. The calibration budget is conservative because it does not credit the three hard overrides.

Reject any candidate exceeding 17.5% missed positives or 85% priority workload in any calibration scenario, or flagging even the cleanest possible full queue. Among survivors minimize the worst scenario false-positive rate, then total workload, then prefer a larger knee and a larger floor. Reject any candidate that marks at least 95% of a saturation band. If none passes, stop before evaluation. The refitted priority value is a ranking statistic, not a calibrated probability.

Use a fixed seed bootstrap over independent evaluation streams with 1,000 draws per estimate. Report the 2.5th and 97.5th percentiles. For an exploratory pass require upper bounds of 20% missed positives and 85% priority workload per scenario. Separately require at least 100 positives and negatives and an upper miss bound of 20% and an upper workload bound below 95% in each saturated queue band, including exactly full queues. Counts are true positives, false positives, true negatives and false negatives in that order. Examine misses by band even when the workload check passes.

These are experimental screening limits chosen for this study. No operational limit or authorization is implied. The intervals are descriptive and are not simultaneous confidence bounds. Independent evaluation on authorized operational data remains required.

## Reproduce

From the clinical-gateway directory with a new output path, run `python -I -B tools/study_queue_priority.py --output queue-study.json`. The script verifies source digests, accepts no user records, makes no network calls, and writes one research report. The normal service and release tooling do not import it.

## Measured outcomes

The bounded priority rule removed the all-positive decision in each saturated queue band. It would also leave 1,317 simulated positives outside the priority set under saturation. **Keep it offline.** Its exploratory pass describes the limits fixed above. It provides no authority to change service behavior. The threshold-only and ordinary refit controls still marked every saturated example.

| Scenario, 20,000 rows each | Published misses | Candidate misses | Published false positives | Candidate false positives | Candidate priority share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original distribution | 802 | 623 | 4,600 | 6,990 | 50.80% |
| Frequent faults | 579 | 394 | 5,507 | 7,844 | 69.27% |
| Longer outages | 1,351 | 453 | 4,134 | 9,079 | 67.71% |
| Queue saturation | 0 | 1,317 | 10,124 | 7,667 | 81.13% |
| Higher TLS fault weight | 1,012 | 624 | 3,833 | 6,167 | 50.52% |

At exactly full utilization, the candidate marked 1,067 of 1,255 examples and missed 117 of 912 positives. During longer outages the candidate issued 4,945 additional false positives. A site must determine what workload and missed-alert rates it can accept before an independent evaluation. The simulator cannot provide those limits.

## Separate ranking comparison

The candidate passed the exploratory screen but is unsuitable as a replacement. On 20,000 saturation cases it would have missed 1,317 positives. During longer outages its false positives rose from 4,134 to 9,079. The [full first experiment](queue-priority-results.json) is fixed before the following comparison.

A second experiment uses only the fitted weights to order already flagged rows. It leaves every original decision in place. Each of five scenarios uses 200 independently simulated, already available batches of 100 rows from fresh seeds starting at 285000. Review budgets of 10, 25 and 50 mean the first positions inspected, never a truncation. Compare arrival order, urgent cases first with stable arrival order, then two rankings for the remaining cases using the published score and refitted score respectively. Both rankings keep the urgent group first in original order. Alert membership comes directly from the kernel's decision before rounding. The displayed score of 0.16 can represent decisions on either side of the boundary. The regression includes both outcomes. Replaying all frozen streams after this correction changed no reported counts or rates.

The main descriptive outcome is the number of simulated positives among the first 25 reviewed per batch under saturation. Compare the refitted ranking directly with the published score ranking under the same urgent-first rule. Include paired batch bootstrap intervals and counts of batches that got worse. The experiment models no service time, operator behavior, wall-clock delay or site distribution. Run `python -I -B tools/study_queue_order.py --output queue-order.json` from the same directory. The resulting order is never connected to the gateway.

In the [second study](queue-order-results.json), the saturated batches contained 20,000 original alerts, with 9,963 simulated positives. Each ordering retained every alert. Across the first 25 positions of each batch, arrival order put 2,510 positives in the 5,000 review slots. Urgent-first ordering yielded 3,331. Sorting the remainder by published score yielded 4,136 and by refitted score 4,148. The paired interval for the 12 additional cases was −20 to +46, and 64 of 200 batches had fewer early positives with the refit. This comparison provides no clear advantage for retraining under saturation. It measures ordering only. The backlog and original alert count are unchanged.

Neither approach is ready for live use. The next evaluation needs independent, permissioned telemetry with verified outcomes, sequence and arrival times, staffing capacity, service deadlines, and site-specific acceptance and rollback criteria.
