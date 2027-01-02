// SPDX-License-Identifier: Apache-2.0
// Contract tests for the training dashboard. Run by tests/test_forge_qualification_factory.py,
// which sets DASHBOARD_DIR to a folder that build_dashboard.py just wrote.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { validateGraph, tone } from "../training/dashboard/evidence-graph.mjs";
import { validateEvidence, lossGeometry, lossStateText, heldoutRows } from "../training/dashboard/charts.mjs";

const read = (name) => readFileSync(join(process.env.DASHBOARD_DIR, name), "utf8");

test("the page accepts what the builder writes and draws only recorded points", () => {
  const graph = validateGraph(JSON.parse(read("graph.json")));
  const doc = validateEvidence(JSON.parse(read("evidence.json")));
  assert.equal(graph.observed_at, doc.observed_at);
  assert.equal(graph.domain, "training");
  const shape = lossGeometry(doc.loss[0], 900, 260);
  assert.deepEqual(shape.points.map((p) => [p.step, p.loss]), [[10, 2.5], [20, 1.5]]);
  assert.deepEqual(heldoutRows(doc).map((r) => [r.metric, r.value, r.n, r.who]), [["accuracy", "0.5", "12", "independent"]]);
  assert.ok(!graph.nodes.some((n) => tone(n.state) === "unclassified"), "every emitted state has a tone");
});

test("evidence that is not bound or not recorded is refused", () => {
  const doc = () => JSON.parse(read("evidence.json"));
  const cases = [
    [(d) => { d.loss[0].trainer_state_sha256 = null; }, "LOSS_EVIDENCE_UNBOUND"],
    [(d) => { d.loss[0].state = "NO_TRAINER_EVIDENCE"; }, "LOSS_POINTS_WITHOUT_EVIDENCE"],
    [(d) => { d.loss[0].points.reverse(); }, "LOSS_POINT"],
    [(d) => { d.heldout[0].results[0].ci_low = 0.9; }, "HELDOUT_INTERVAL"],
    [(d) => { d.heldout[0].results[0].n = 0; }, "HELDOUT_RESULT"],
    [(d) => { d.schema = "other"; }, "EVIDENCE_SCHEMA"],
  ];
  for (const [change, code] of cases) {
    const d = doc();
    change(d);
    assert.throws(() => validateEvidence(d), { message: code }, code);
  }
});

test("no trainer evidence means no chart", () => {
  const series = { run_id: "r", run_status: "STARTED", state: "NO_TRAINER_EVIDENCE", points: [], trainer_state_sha256: null };
  assert.equal(lossGeometry(series, 900, 260), null);
  assert.match(lossStateText(series), /^No trainer evidence/);
});

test("the page fails closed and every element it uses exists", () => {
  const html = read("index.html");
  const app = read("app.mjs");
  for (const marker of ['id="flat"', 'id="rows"', 'id="heldout-rows"', "<noscript>"]) assert.ok(html.includes(marker), marker);
  for (const marker of ["NO_GRAPH_PUBLISHED", "EVIDENCE_FROM_ANOTHER_BUILD", "prefers-reduced-motion", 'import("three")']) assert.ok(app.includes(marker), marker);
  for (const banned of ["Math.random", "setInterval", "innerHTML"]) assert.ok(!app.includes(banned), banned);
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
  for (const [, id] of app.matchAll(/\$\("([^"]+)"\)/g)) assert.ok(ids.has(id), "page lacks #" + id);
});
