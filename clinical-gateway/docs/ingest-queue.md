# Reading a live-shadow ingest queue

Select the transport ID and use **Refresh status**. Each response is a single observation of that receiver. Start, status and stop use the same status shape. Changing the ID, backend or authentication clears the snapshot. A running listener can have a full queue. An empty waiting queue can have an active worker.

| Field | Interpretation |
|---|---|
| `queue_depth` and `queue_capacity` | Waiting messages and the bounded number of waiting slots. A full snapshot does not imply a rejection. A sender can still obtain a slot before its existing timeout. |
| `queue_in_flight` | Messages removed from this FIFO whose worker has yet to finish the task. There is one worker per transport. |
| `queue_oldest_wait_ms` | Monotonic time since the oldest waiting item entered the FIFO, in whole milliseconds. Empty queues report null. A new item can report zero. This excludes producer wait, execution, file finalization and upstream buffering. |
| `queue_rejected` | Count of attempts that hit the admission timeout during this receiver's lifetime. |
| `queue_success_after_rejection` | Null before the first rejection. False after a rejection until a new admission started after that rejection and its ingest succeeded. A later rejection resets this observation. |

The receiver records the rejection count when an admission starts. Neither a late success from older work nor a newly available slot proves the receiver processed a newer submission. A positive observation says nothing about delivery of rejected messages. Reconcile those with the sender before any approved replay. Never retry solely from this display. The existing ACK, timeout and duplicate-handling paths still decide what happens to each message.

Keep modeled queue utilization separate from observed queue occupancy. These observations do not score a model, authorize an export, qualify a site or prove readiness. The UI withholds inconsistent telemetry. It makes no background requests.

## Engineering references

[Amazon on queue backlogs](https://aws.amazon.com/builders-library/avoiding-insurmountable-queue-backlogs/) explains why waiting time can reveal a stalled consumer. [NVIDIA Triton metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html) separate pending work from active execution. [Prometheus instrumentation guidance](https://prometheus.io/docs/practices/instrumentation/) distinguishes queue and worker observations. [Google SRE on overload](https://sre.google/sre-book/handling-overload/) describes the risk of retries amplifying demand.
