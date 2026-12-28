// SPDX-License-Identifier: Apache-2.0
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const html = fs.readFileSync(path.join(__dirname, "../frontend/index.html"), "utf8");
const nodes = new Map();
const requests = [];
function element(id) {
  assert.ok(html.includes('id="' + id + '"'), id);
  if (!nodes.has(id)) nodes.set(id, {
    id, events: {}, checked: true, textContent: "",
    value: ({mode: "MOCK", backend: "http://localhost:8000", apiToken: ""})[id] ?? "0",
    addEventListener(type, callback) { (this.events[type] ??= []).push(callback); }
  });
  return nodes.get(id);
}

// Exercise the packaged handlers with controllable response order and no network.
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0], {
  URL, document: {getElementById: element}, window: {addEventListener() {}},
  fetch: () => new Promise(resolve => requests.push((data, ok = true) => resolve({
    ok, status: ok ? 200 : 503,
    text: async () => typeof data === "string" ? data : JSON.stringify(data)
  })))
});
function fire(id, type = "click") {
  const target = element(id);
  return Promise.all(target.events[type].map(f => f({currentTarget: target})));
}
const [healthy, attention] = JSON.parse(fs.readFileSync(0, "utf8"));
const score = (changes = {}) => ({ok: true, advisory: {...healthy, ...changes}});
const status = {
  ok: true, configured: true, purpose: healthy.purpose,
  features: Object.keys(healthy.normalized_feature_contributions),
  authority: "advisory_only_no_ack_release_or_clinical_authority",
  truth_boundary: "synthetic_operational_advisory_not_clinical_authority"
};
const pill = element("modelPill");
const output = element("modelOutput");
async function attempt(data, state, id = "scoreModel", ok = true) {
  const pending = fire(id);
  assert.equal(output.textContent, "");
  assert.equal(pill.className, "status-pill warn");
  requests.shift()(data, ok);
  await pending;
  assert.equal(pill.className, "status-pill " + state);
  assert.equal(element(id).disabled, false);
  if (data?.configured === false) assert.equal(pill.textContent, "Not configured");
  else if (state === "bad") assert.equal(output.textContent, "No verified response.");
}

async function run() {
  await attempt(score(), "good");
  assert.equal(pill.textContent, "No synthetic alert");
  await attempt(score(attention), "warn");
  assert.equal(pill.textContent, "Operator attention");
  for (const flag of [true, false]) {
    await attempt(score({
      operator_attention_score: healthy.decision_threshold, operator_attention_required: flag
    }), flag ? "warn" : "good");
  }
  for (const data of [
    "{malformed", null, {}, {ok: true}, {...score(), ok: false}, {...score(), extra: "unexpected"},
    ...[undefined, 0, null, "false", true].map(operator_attention_required => score({operator_attention_required})),
    score({schema: "wrong"}), score({operator_attention_score: -1}), score({decision_threshold: 1}),
    score({normalized_feature_contributions: {}}), score({authority: {...healthy.authority, extra: false}}),
    ...Object.keys(healthy.authority).map(key => score({authority: {...healthy.authority, [key]: true}}))
  ]) await attempt(data, "bad");
  await attempt(score(), "bad", "scoreModel", false);
  await attempt({...status, configured: "false"}, "bad", "checkModel");
  await attempt({...status, features: []}, "bad", "checkModel");
  await attempt({...status, configured: false}, "bad", "checkModel");
  await attempt(status, "good", "checkModel");
  await fire("modelQueueUtilization", "input");
  assert.equal(output.textContent, "");
  const editing = fire("scoreModel");
  await fire("backend", "change");
  requests.shift()(score());
  await editing;
  assert.equal(output.textContent, "");
  assert.equal(pill.className, "status-pill warn");
  for (const ok of [true, false]) {
    const stale = fire("scoreModel");
    const late = requests.shift();
    await attempt(status, "good", "checkModel");
    const saved = [pill.textContent, output.textContent];
    late(score(), ok);
    await stale;
    assert.deepEqual([pill.textContent, output.textContent], saved);
  }
  element("modelQueueUtilization").value = "";
  await fire("scoreModel");
  assert.equal(requests.length, 0);
  assert.equal(pill.className, "status-pill bad");
}
run().catch(err => { console.error(err); process.exitCode = 1; });
