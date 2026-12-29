// SPDX-License-Identifier: Apache-2.0
// Training evidence (szl.forge.training-evidence/v1): validation, loss chart geometry and
// held-out result rows. Pure functions, no DOM and no network. Points are placed exactly
// where they were recorded: no smoothing, no interpolation, no invented observations.

export const EVIDENCE_SCHEMA = "szl.forge.training-evidence/v1";
export const LOSS_STATES = ["MEASURED", "NO_LOSS_RECORDED", "NO_TRAINER_EVIDENCE", "TRAINER_STATE_NOT_SUPPLIED"];

const STAMP = /^20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ$/;
const SHA = /^[0-9a-f]{64}$/;

function fail(code) {
  throw new Error(code);
}

const finite = (value) => typeof value === "number" && Number.isFinite(value);

export function validateEvidence(doc) {
  if (doc === null || typeof doc !== "object" || Array.isArray(doc)) fail("EVIDENCE_SHAPE");
  if (doc.schema !== EVIDENCE_SCHEMA) fail("EVIDENCE_SCHEMA");
  if (typeof doc.observed_at !== "string" || !STAMP.test(doc.observed_at)) fail("EVIDENCE_TIME");
  if (!Array.isArray(doc.loss) || !Array.isArray(doc.heldout)) fail("EVIDENCE_SHAPE");
  for (const series of doc.loss) {
    if (series === null || typeof series !== "object" || typeof series.run_id !== "string" || !series.run_id) fail("LOSS_SERIES");
    if (!LOSS_STATES.includes(series.state) || !Array.isArray(series.points)) fail("LOSS_SERIES");
    if (series.state !== "MEASURED" && series.points.length) fail("LOSS_POINTS_WITHOUT_EVIDENCE");
    if (series.state === "MEASURED" && (!SHA.test(series.trainer_state_sha256 || "") || !series.points.length)) fail("LOSS_EVIDENCE_UNBOUND");
    let previous = 0;
    for (const point of series.points) {
      if (!Number.isSafeInteger(point.step) || point.step <= previous || !finite(point.loss)) fail("LOSS_POINT");
      previous = point.step;
    }
  }
  for (const row of doc.heldout) {
    if (row === null || typeof row !== "object" || typeof row.run_id !== "string" || typeof row.independent !== "boolean") fail("HELDOUT_ROW");
    if (!["MEASURED", "FAILED"].includes(row.status) || !SHA.test(row.heldout_commitment_sha256 || "") || !Array.isArray(row.results)) fail("HELDOUT_ROW");
    for (const result of row.results) {
      if (typeof result.metric !== "string" || !finite(result.value) || !Number.isSafeInteger(result.n) || result.n <= 0) fail("HELDOUT_RESULT");
      const both = result.ci_low === null && result.ci_high === null;
      if (!both && !(finite(result.ci_low) && finite(result.ci_high) && result.ci_low <= result.value && result.value <= result.ci_high)) fail("HELDOUT_INTERVAL");
    }
  }
  return doc;
}

// Linear axes over the recorded range. Returns null when there is nothing recorded to draw.
export function lossGeometry(series, width, height, pad = 40) {
  if (series.state !== "MEASURED" || !series.points.length) return null;
  const steps = series.points.map((p) => p.step);
  const losses = series.points.map((p) => p.loss);
  const xMin = Math.min(...steps);
  const xMax = Math.max(...steps);
  const yMin = Math.min(...losses);
  const yMax = Math.max(...losses);
  const sx = (step) => (xMax === xMin ? width / 2 : pad + ((step - xMin) / (xMax - xMin)) * (width - 2 * pad));
  const sy = (loss) => (yMax === yMin ? height / 2 : height - pad - ((loss - yMin) / (yMax - yMin)) * (height - 2 * pad));
  return {
    xMin, xMax, yMin, yMax,
    points: series.points.map((p) => ({ step: p.step, loss: p.loss, x: sx(p.step), y: sy(p.loss) })),
  };
}

export function lossStateText(series) {
  return {
    MEASURED: series.points.length + " recorded loss points up to step " + series.global_step,
    NO_LOSS_RECORDED: "Trainer state exists but records no loss values",
    NO_TRAINER_EVIDENCE: "No trainer evidence: no checkpoint names a trainer state for this run",
    TRAINER_STATE_NOT_SUPPLIED: "A checkpoint names a trainer state, but its bytes were not supplied to this view",
  }[series.state];
}

export function heldoutRows(doc) {
  const rows = [];
  for (const evaluation of doc.heldout) {
    const who = evaluation.independent ? "independent" : "self-reported";
    if (!evaluation.results.length) {
      rows.push({ run_id: evaluation.run_id, metric: "none recorded", value: "", n: "", interval: "", who, status: evaluation.status });
    }
    for (const result of evaluation.results) {
      rows.push({
        run_id: evaluation.run_id,
        metric: result.metric,
        value: String(result.value),
        n: String(result.n),
        interval: result.ci_low === null ? "not reported" : result.ci_low + " to " + result.ci_high,
        who,
        status: evaluation.status,
      });
    }
  }
  return rows;
}
