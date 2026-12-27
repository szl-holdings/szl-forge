// SPDX-License-Identifier: MIT
// Node 24+ can run this directly with node --test tests/receipt-fixtures.test.mjs.
import assert from 'node:assert/strict';
import test from 'node:test';
import { buildCanonicalPolicyPOVM, applyPOVM } from '../src/a11oy-povm.ts';
import { QBistCredenceManager } from '../src/a11oy-qbist-credence.ts';
import { ENOCH_EPOCH_MS, gregorianToEnoch } from '../src/terra-364day-scheduler.ts';

test('outcome selection conditions the posterior', () => {
  const manager = new QBistCredenceManager();
  for (const id of ['a', 'b', 'c']) manager.init(id, 2);
  const a = manager.update('a', [0.8, 0.2], 0);
  const b = manager.update('b', [0.8, 0.2], 1);
  const c = manager.update('c', [[0.2, 0.5], [0.7, 0.2], [0.1, 0.3]], 2);
  assert.ok(Math.abs(a.posteriorWeights[0] - 0.8) < 1e-12);
  assert.ok(Math.abs(b.posteriorWeights[0] - 0.2) < 1e-12);
  assert.ok(Math.abs(c.posteriorWeights[0] - 0.25) < 1e-12);
  assert.throws(() => manager.update('a', [0, 0], 0), RangeError);
  assert.throws(() => manager.update('a', [0.1, 0.2], 2), RangeError);
  assert.throws(() => manager.update('a', [[0.1, 0.2], [0.2, 0.1]], 1), RangeError);
});

test('probabilities belong to measurements and depend on the input state', () => {
  const povm = buildCanonicalPolicyPOVM(0.9, 0.8);
  assert.ok(povm.elements.every(element => !('probability' in element)));
  for (const [state, expected] of [
    [[[1, 0], [0, 0]], [0.9, 0.1, 0]],
    [[[0, 0], [0, 1]], [0, 0.2, 0.8]],
    [[[0.5, 0.5], [0.5, 0.5]], [0.45, 0.15, 0.4]],
  ]) {
    const actual = applyPOVM(povm, state).map(value => value.probability);
    assert.ok(actual.every((p, i) => Math.abs(p - expected[i]) < 1e-12));
  }
  assert.throws(() => applyPOVM(povm, [[0.5, 1], [1, 0.5]]), RangeError);
  assert.throws(() => buildCanonicalPolicyPOVM(NaN, 0.5), RangeError);
});

test('calendar bounds hold before, during, and after the epoch year', () => {
  const at = day => gregorianToEnoch(new Date(ENOCH_EPOCH_MS + day * 86400000));
  for (let day = -364; day < 728; day++) {
    const date = at(day);
    assert.ok(date.month >= 1 && date.month <= 12);
    assert.ok(date.dayOfYear >= 1 && date.dayOfYear <= 364);
  }
  assert.equal(at(-1).dayOfYear, 364);
  for (let day = 360; day < 364; day++) assert.equal(at(day).month, 12);
  assert.equal(at(364).month, 1);
  assert.equal(at(364).year, 2);
});
