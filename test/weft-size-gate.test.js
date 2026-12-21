import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// The 30MB deployment ruling (issue #84): the shipped linker must fit the
// in-browser budget. The size gate is exercised through the evaluation script's
// dependency-light --self-test with fake artifacts (no models, no GPU): an
// artifact under the limit passes, one over the limit or missing fails closed.

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'evaluate-weft-v5-gates.py');
const PYTHON = process.env.PYTHON || 'python';

function runScript(args) {
  return spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
}

let runtimeAvailable;
function probeRuntimeAvailable() {
  if (runtimeAvailable === undefined) {
    const probe = spawnSync(PYTHON, ['-c', 'import numpy, torch, transformers'],
      { encoding: 'utf8', timeout: 120000 });
    runtimeAvailable = probe.status === 0;
  }
  return runtimeAvailable;
}

test('size gate: under/at-limit artifacts pass, over-limit and missing fail closed', (t) => {
  if (!probeRuntimeAvailable()) {
    t.skip('the evaluation runtime (numpy, torch, transformers) is unavailable on this interpreter');
    return;
  }
  const run = runScript(['--self-test']);
  assert.equal(run.status, 0, run.stderr);
  const summary = JSON.parse(run.stdout.trim().split(/\r?\n/).filter(Boolean).pop());
  assert.equal(summary.ok, true);
  assert.equal(summary.checks.underLimitPasses, true);
  assert.equal(summary.checks.atLimitPasses, true);
  assert.equal(summary.checks.overLimitFailsClosed, true);
  assert.equal(summary.checks.missingFailsClosed, true);
});

test('size gate: the release receipt template records the byte count and its limit', () => {
  const source = fs.readFileSync(SCRIPT, 'utf8');
  assert.match(source, /"quantizedModelBytes": quantized_bytes/);
  assert.match(source, /"quantizedModelBytesLimit": QUANTIZED_MODEL_BYTES_LIMIT/);
  assert.match(source, /QUANTIZED_MODEL_BYTES_LIMIT = 30_000_000/);
});
