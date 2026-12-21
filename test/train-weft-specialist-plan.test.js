import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the trainer's SE no-harness path (issue #83): --mode plan
// must accept --skip-harness-eval and disclose the skip, while the default plan
// output stays exactly as it was. Plan mode imports no torch, so it runs here.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'train-weft-specialist.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });

test('plan mode accepts --skip-harness-eval and discloses it without other changes', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-trainer-plan-'));
  const trainData = path.join(dir, 'train.jsonl');
  fs.writeFileSync(trainData, JSON.stringify({
    id: 'train-se-same-thread-positive-0',
    textA: 'anchor text',
    textB: 'candidate text',
    label: 'positive',
    provenance: { themes: ['testing', 'testing'] },
    pairType: 'se-same-thread-positive',
  }) + '\n');
  const harness = path.join(dir, 'harness-stub.py');
  fs.writeFileSync(harness, '# stub\n');
  const common = ['--mode', 'plan', '--train-data', trainData, '--harness', harness];

  const base = run(common);
  assert.equal(base.status, 0, base.stderr);
  const basePlan = JSON.parse(base.stdout);
  assert.equal('harnessEval' in basePlan, false, 'default plan must not grow a skip key');
  assert.equal('args' in basePlan, false, 'default plan must not grow an args key');

  const skipped = run([...common, '--skip-harness-eval']);
  assert.equal(skipped.status, 0, skipped.stderr);
  const skipPlan = JSON.parse(skipped.stdout);
  assert.match(skipPlan.harnessEval, /skipped \(--skip-harness-eval\), SE lane #83/);
  assert.equal(skipPlan.args.skipHarnessEval, true);

  const { harnessEval, args, ...rest } = skipPlan;
  assert.deepEqual(rest, basePlan, 'skip adds disclosure only, changing nothing else');
});
