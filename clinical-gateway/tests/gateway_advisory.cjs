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
  fetch: () => new Promise(resolve => requests.push((data, ok = true, status = ok ? 200 : 503) => resolve({
    ok, status,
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

async function queueChecks() {
  const id = "synthetic-queue";
  const state = element("queueState");
  const meter = element("queueMeter");
  element("transportId").value = id;
  const full = {
    transport_id: id, running: true, queue_depth: 1, queue_capacity: 1, queue_in_flight: 1,
    queue_oldest_wait_ms: 0, queue_rejected: 1, queue_success_after_rejection: false,
    messages_total: 2, messages_succeeded: 1, messages_failed: 1
  };
  const result = fields => ({ok: true, operation: "transport-status", transports: {...full, ...fields}});
  const input = element("modelQueueUtilization").value;
  async function snapshot(fields) {
    const pending = fire("transportStatus");
    assert.equal(meter.hidden, true);
    requests.shift()(result(fields));
    await pending;
  }
  await snapshot({});
  assert.equal(state.textContent, "Full");
  assert.equal(meter.value, meter.max);
  assert.equal(meter.hidden, false);
  assert.equal(element("queueAge").textContent, "0 ms");
  assert.equal(element("queueSlots").textContent, "1 / 1");
  assert.equal(element("transportPill").textContent, "Running · unvalidated");
  assert.equal(element("queueRefusals").textContent, "1");
  await snapshot({queue_capacity: 4096, queue_oldest_wait_ms: 700});
  assert.equal(state.textContent, "Waiting");
  assert.equal(element("queueAge").textContent, "700 ms");
  const free = {queue_depth: 0, queue_oldest_wait_ms: null};
  await snapshot(free);
  assert.equal(state.textContent, "Processing");
  assert.match(element("queueNote").textContent, /No new ingest/);
  await snapshot({...free, queue_in_flight: 0, queue_success_after_rejection: true});
  assert.equal(state.textContent, "Empty");
  assert.match(element("queueNote").textContent, /remains unconfirmed/);
  await snapshot({...free, queue_rejected: 0, queue_success_after_rejection: null});
  assert.match(element("queueNote").textContent, /No queue rejections/);
  for (const fields of [
    {queue_depth: 2}, {queue_capacity: 0}, {queue_capacity: 4097}, {queue_depth: -1},
    {queue_capacity: 1.25}, {queue_in_flight: 2}, {queue_oldest_wait_ms: null}, {queue_depth: 0},
    {queue_oldest_wait_ms: -1}, {queue_rejected: 2}, {queue_success_after_rejection: 1},
    {messages_total: 3}, {messages_failed: true}, {queue_depth: Number.MAX_SAFE_INTEGER + 1},
    {queue_success_after_rejection: true, messages_succeeded: 0, messages_total: 1},
    {queue_rejected: 0}, {queue_success_after_rejection: null}, {queue_in_flight: undefined}
  ]) {
    await snapshot(fields);
    assert.equal(state.textContent, "No snapshot");
    assert.equal(element("queueSlots").textContent, "—");
    assert.equal(meter.hidden, true);
  }
  const stale = fire("transportStatus");
  await fire("transportId", "input");
  requests.shift()(result({}));
  await stale;
  assert.equal(meter.hidden, true);
  assert.equal(state.textContent, "No snapshot");
  assert.equal(element("modelQueueUtilization").value, input);
  assert.equal(requests.length, 0);
}

async function transportChecks() {
  const transport = element("transportPill");
  const view = element("transportOutput");
  const id = "synthetic-shadow";
  element("transportId").value = id;
  assert.match(html, /id="transportPill">Status unknown</);
  const stop = {ok: true, operation: "transport-stop", status: {transport_id: id, running: false}};
  const drain = {ok: false, operation: "transport-stop", transport_id: id, code: "TRANSPORT_DRAIN_PENDING"};
  const inactive = {ok: true, operation: "transport-status", transports: stop.status};
  async function reply(button, value, expected, code = 200) {
    const pending = fire(button);
    assert.equal(transport.textContent, "Status unknown");
    requests.shift()(value, code >= 200 && code < 300, code);
    await pending;
    assert.equal(transport.textContent, expected);
    assert.equal(element(button).disabled, false);
  }
  const pendingFiles = { ...stop.status, pending_files: 1 };
  await reply("transportStatus", {...inactive, transports: pendingFiles}, "Draining · retry stop · pending files 1");
  await reply("transportStatus", {...inactive, transports: {...pendingFiles, running: true}},
    "Running · unvalidated · pending files 1");
  await reply("stopTransport", {...stop, status: pendingFiles}, "Stop unconfirmed");
  await reply("stopTransport", {...stop, status: {...stop.status, pending_files: 0}}, "Stopped · unvalidated");
  for (const value of [true, null, -1, 1.5, "0", 4097]) {
    await reply("transportStatus", {...inactive, transports: {...stop.status, pending_files: value}}, "Status unknown");
  }
  await reply("stopTransport", {...stop, status: {...stop.status, kind: "file-drop"}}, "Stop unconfirmed");
  await reply("stopTransport", drain, "Draining · retry stop", 409);
  await reply("transportStatus", inactive, "Receiver inactive · stop unconfirmed");
  await reply("stopTransport", stop, "Stopped · unvalidated");
  for (const invalid of [
    null, "not JSON", {}, {...stop, ok: false}, {...stop, operation: "transport-status"},
    {...stop, status: {...stop.status, running: true}}, {...stop, status: {...stop.status, running: 0}},
    {...stop, status: {...stop.status, transport_id: "another"}}
  ]) await reply("stopTransport", invalid, "Stop unconfirmed");
  await reply("stopTransport", stop, "Stop unconfirmed", 202);
  await reply("stopTransport", drain, "Stop unconfirmed", 503);
  await reply("stopTransport", {...drain, transport_id: "another"}, "Stop unconfirmed", 409);
  await reply("transportStatus", {...inactive, transports: [stop.status]}, "Status unknown");
  const late = fire("stopTransport");
  const respond = requests.shift();
  await reply("transportStatus", {...inactive, transports: {...stop.status, running: true}}, "Running · unvalidated");
  const saved = view.textContent;
  respond(stop);
  await late;
  assert.equal(transport.textContent, "Running · unvalidated");
  assert.equal(view.textContent, saved);
  const pending = fire("stopTransport");
  element("transportId").value = "replacement";
  await fire("transportId", "input");
  requests.shift()(stop);
  await pending;
  assert.equal(transport.textContent, "Status unknown");
  assert.equal(view.textContent, "");
  assert.equal(requests.length, 0);
}

async function run() {
  await transportChecks();
  await queueChecks();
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
