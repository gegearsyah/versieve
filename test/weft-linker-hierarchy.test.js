import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the linker-driven hierarchy builder: runs as a child process
// against synthetic worlds in the OS temp dir, so no torch model and no repo data
// is touched. Scores are injected as plain numbers.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'build-weft-linker-hierarchy.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());

function world(name, spec) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-lh-' + name + '-'));
  const unitsFile = path.join(dir, 'units.json');
  fs.writeFileSync(unitsFile, JSON.stringify({
    modelSha256: spec.modelSha256 ?? null,
    k: spec.k ?? null,
    units: spec.units,
  }));
  const pairsFile = path.join(dir, 'pairs.json');
  fs.writeFileSync(pairsFile, JSON.stringify(spec.pairs));
  const threadsFile = path.join(dir, 'threads.json');
  fs.writeFileSync(threadsFile, JSON.stringify(spec.threads ?? {}));
  return { dir, units: unitsFile, pairs: pairsFile, threads: threadsFile, out: path.join(dir, 'out.json') };
}

const runMode = (w, extra = []) => run(['--mode', 'run', '--units', w.units,
  '--pairs', w.pairs, '--threads', w.threads, '--out', w.out, ...extra]);
const compileMode = (w, extra = []) => run(['--mode', 'compile', '--units', w.units,
  '--pairs', w.pairs, '--threads', w.threads, '--out', w.out, ...extra]);

test('plan mode prints the plan and exits clean', () => {
  const r = run(['--mode', 'plan']);
  assert.equal(r.status, 0, r.stderr);
  const plan = JSON.parse(r.stdout);
  assert.equal(plan.kind, 'weft-linker-hierarchy-plan');
  assert.equal(plan.seed, 20261130);
});

test('affinity averages observed pairs and merges the global argmax one round at a time', () => {
  const w = world('affinity', {
    units: [
      { key: 'a', theme: 't', textPreview: 'alpha' },
      { key: 'b', theme: 't', textPreview: 'bravo' },
      { key: 'c', theme: 't', textPreview: 'charlie' },
    ],
    // (a,b) is the global argmax. The (a,c) zero is observed, so it must pull
    // the average of (ab, c) down to 0.35 and stop the round at rung 0.5.
    pairs: [
      { a: 'a', b: 'b', linkScore: 1.0, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.7, pairType: 'x', sameThread: false },
      { a: 'a', b: 'c', linkScore: 0.0, pairType: 'x', sameThread: false },
    ],
    threads: { a: 't1', b: 't1', c: 't2' },
  });
  const r = runMode(w, ['--thresholds', '0.5']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(receipt.levels[0].assignments, [['a', 'b'], ['c']]);
});

test('a cluster pair with no observed pairs cannot merge', () => {
  const w = world('unobserved', {
    units: ['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.9, pairType: 'x', sameThread: true },
      { a: 'c', b: 'd', linkScore: 0.9, pairType: 'x', sameThread: true },
    ],
    threads: { a: 't1', b: 't1', c: 't2', d: 't2' },
  });
  const r = runMode(w, ['--thresholds', '0.5']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(receipt.levels[0].assignments, [['a', 'b'], ['c', 'd']]);
});

test('an affinity tie merges the lexicographically smallest member-key pair', () => {
  const w = world('tie', {
    units: ['a', 'b', 'c', 'p', 'q'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    // (p,q) and (b,c) settle early, so the cluster {p,q} is older than {b,c}
    // yet sorts larger. At the 0.9 tie, cluster-index order would pick (a,{p,q});
    // the pinned member-key rule picks ("a","b|c") over ("a","p|q").
    pairs: [
      { a: 'p', b: 'q', linkScore: 1.0, pairType: 'x', sameThread: false },
      { a: 'b', b: 'c', linkScore: 0.95, pairType: 'x', sameThread: false },
      { a: 'a', b: 'p', linkScore: 0.9, pairType: 'x', sameThread: false },
      { a: 'a', b: 'b', linkScore: 0.9, pairType: 'x', sameThread: false },
      { a: 'b', b: 'p', linkScore: 0.0, pairType: 'x', sameThread: false },
    ],
    threads: { a: 'ta', b: 'tb', c: 'tc', p: 'tp', q: 'tq' },
  });
  const r = runMode(w, ['--thresholds', '0.9']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(receipt.levels[0].assignments, [['a', 'b', 'c'], ['p', 'q']]);
});

test('the descending ladder records a level per rung with tree-shaped stats', () => {
  const w = world('ladder', {
    units: ['a', 'b', 'c'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.9, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.8, pairType: 'x', sameThread: false },
      { a: 'a', b: 'c', linkScore: 0.1, pairType: 'x', sameThread: false },
    ],
    threads: { a: 't1', b: 't1', c: 't2' },
  });
  const r = runMode(w, ['--linkage', 'average', '--thresholds', '0.9,0.4']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(receipt.levels.map((l) => l.threshold), [0.9, 0.4]);
  assert.deepEqual(receipt.levels.map((l) => l.clusterCount), [2, 1]);
  assert.deepEqual(receipt.levels.map((l) => l.singleDocClusters), [1, 0]);
  assert.ok(Math.abs(receipt.levels[0].distanceThreshold - 0.1) < 1e-9);
  assert.deepEqual(receipt.levels[0].assignments, [['a', 'b'], ['c']]);
  assert.deepEqual(receipt.levels[1].assignments, [['a', 'b', 'c']]);
  const levelKeys = ['assignments', 'clusterCount', 'distanceThreshold', 'singleDocClusters',
    'sizeMax', 'sizeMedian', 'sizeMin', 'threshold'].sort();
  assert.deepEqual(Object.keys(receipt.levels[0]).sort(), levelKeys);
});

test('each theme stops at the rung maximizing observed-pair thread purity', () => {
  const w = world('stops', {
    units: [
      ...['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 'T', textPreview: k })),
      ...['e', 'f', 'g'].map((k) => ({ key: k, theme: 'U', textPreview: k })),
    ],
    pairs: [
      // Theme T: clean threads merge at 0.9; the 0.85 bridge only merges at 0.6
      // and pollutes the cluster, so 0.9 must win.
      { a: 'a', b: 'b', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'c', b: 'd', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.85, pairType: 'x', sameThread: false },
      // Theme U: nothing clears 0.9, so its only evidence appears at 0.6.
      { a: 'e', b: 'f', linkScore: 0.7, pairType: 'x', sameThread: true },
    ],
    threads: { a: 't1', b: 't1', c: 't2', d: 't2', e: 'u1', f: 'u1', g: 'u2' },
  });
  const r = runMode(w, ['--thresholds', '0.9,0.6']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.equal(receipt.operativeRungs.T.threshold, 0.9);
  assert.equal(receipt.operativeRungs.T.purity, 1);
  assert.equal(receipt.operativeRungs.U.threshold, 0.6);
  assert.equal(receipt.operativeRungs.U.purity, 1);
});

test('compile emits same-cluster positives and same-theme different-cluster hard negatives', () => {
  const w = world('compile', {
    units: [
      { key: 'a', theme: 'T1', textPreview: 'alpha one' },
      { key: 'b', theme: 'T1', textPreview: 'alpha two' },
      { key: 'c', theme: 'T1', textPreview: 'alpha three' },
      { key: 'd', theme: 'T2', textPreview: 'beta one' },
      { key: 'e', theme: 'T2', textPreview: 'beta two' },
    ],
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'd', b: 'e', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.3, pairType: 'x', sameThread: false },
      { a: 'a', b: 'c', linkScore: 0.3, pairType: 'x', sameThread: false },
    ],
    threads: { a: 't1', b: 't1', c: 't2', d: 's1', e: 's1' },
  });
  const r = compileMode(w, ['--thresholds', '0.9']);
  assert.equal(r.status, 0, r.stderr);
  const rows = fs.readFileSync(w.out, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  assert.equal(rows.length, 4);
  const positives = rows.filter((x) => x.pairType === 'hierarchy-same-cluster-positive');
  const hardNegatives = rows.filter((x) => x.pairType === 'hierarchy-same-theme-different-cluster-negative');
  assert.equal(positives.length, 2);
  assert.equal(hardNegatives.length, 2);
  assert.ok(positives.every((x) => x.label === 'positive'));
  assert.ok(hardNegatives.every((x) => x.label === 'negative'));
  const negThemes = new Set(hardNegatives.map((x) => x.provenance.theme));
  assert.deepEqual([...negThemes], ['T1']);
  assert.ok(hardNegatives.every((x) => x.provenance.clusterA !== x.provenance.clusterB));
  assert.ok(rows.every((x) => x.id.startsWith('lh-') && x.id.length === 15));
  assert.equal(new Set(rows.map((x) => x.id)).size, 4);
  const ab = positives.find((x) => [x.textA, x.textB].includes('alpha one'));
  assert.deepEqual([ab.textA, ab.textB].sort(), ['alpha one', 'alpha two']);
});

test('a candidate pool below the recall floor fails closed and writes nothing', () => {
  const w = world('recall', {
    units: ['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    // Two same-thread pairs exist; the pool keeps one, so recall is 0.5.
    pairs: [{ a: 'a', b: 'b', linkScore: 0.9, pairType: 'x', sameThread: true }],
    threads: { a: 't1', b: 't1', c: 't2', d: 't2' },
  });
  const r = runMode(w, ['--floor', '0.99']);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_LINKER_HIERARCHY_PREFILTER_RECALL_BELOW_FLOOR');
  assert.equal(fs.existsSync(w.out), false);
  const c = compileMode(w, ['--floor', '0.99']);
  assert.equal(c.status, 2);
  assert.equal(fs.existsSync(w.out), false);
});

test('the receipt carries the pinned fields and only measured claims', () => {
  const w = world('receipt', {
    modelSha256: 'abc123def456',
    k: 50,
    units: ['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'c', b: 'd', linkScore: 0.95, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.85, pairType: 'x', sameThread: false },
    ],
    threads: { a: 't1', b: 't1', c: 't2', d: 't2' },
  });
  const r = runMode(w, ['--thresholds', '0.9,0.6']);
  assert.equal(r.status, 0, r.stderr);
  const raw = fs.readFileSync(w.out, 'utf8');
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  const dashPattern = new RegExp('[' + String.fromCharCode(0x2013, 0x2014) + ']');
  assert.ok(!dashPattern.test(raw), 'the receipt must not carry hyphen variants beyond ASCII');
  const receipt = JSON.parse(raw);
  assert.equal(receipt.kind, 'weft-linker-hierarchy-v5');
  assert.equal(receipt.seed, 20261130);
  assert.equal(receipt.modelSha256, 'abc123def456');
  assert.deepEqual(receipt.prefilter, {
    k: 50, recall: 1, floor: 0.99, truePositivePairs: 2, keptPositivePairs: 2,
  });
  assert.equal(receipt.levels.length, 2);
  assert.equal(receipt.operativeRungs.t.threshold, 0.9);
  assert.ok(Array.isArray(receipt.mechanicallyVerified) && receipt.mechanicallyVerified.length > 0);
  assert.ok(receipt.mechanicallyVerified.every((s) => typeof s === 'string'));
});

test('complete linkage blocks a merge on its lowest observed pair while average linkage does not', () => {
  const w = world('blocking', {
    units: ['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    // The {a,b,c} and {d} clusters end up with observed cross pairs 1.0, 1.0, 0.4.
    pairs: [
      { a: 'a', b: 'b', linkScore: 1.0, pairType: 'x' },
      { a: 'a', b: 'c', linkScore: 1.0, pairType: 'x' },
      { a: 'b', b: 'c', linkScore: 1.0, pairType: 'x' },
      { a: 'b', b: 'd', linkScore: 1.0, pairType: 'x' },
      { a: 'c', b: 'd', linkScore: 1.0, pairType: 'x' },
      { a: 'a', b: 'd', linkScore: 0.4, pairType: 'x' },
    ],
    threads: { a: 't1', b: 't1', c: 't1', d: 't2' },
  });
  const complete = runMode(w, ['--linkage', 'complete', '--thresholds', '0.9,0.4']);
  assert.equal(complete.status, 0, complete.stderr);
  const completeReceipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(completeReceipt.levels[0].assignments, [['a', 'b', 'c'], ['d']]);
  assert.deepEqual(completeReceipt.levels[1].assignments, [['a', 'b', 'c', 'd']]);
  assert.equal(completeReceipt.linkage, 'complete');
  // The average of the cross pairs 1.0, 1.0 and 0.4 is 0.8, so 0.75 is the
  // average-linkage rung that merges the pair complete linkage keeps apart.
  const average = runMode(w, ['--linkage', 'average', '--thresholds', '0.9,0.75']);
  assert.equal(average.status, 0, average.stderr);
  const averageReceipt = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(averageReceipt.levels[0].assignments, [['a', 'b', 'c'], ['d']]);
  assert.deepEqual(averageReceipt.levels[1].assignments, [['a', 'b', 'c', 'd']]);
  assert.equal(averageReceipt.linkage, 'average');
});

test('the vectorized engine reproduces the reference receipt byte for byte', () => {
  const units = [];
  const threads = {};
  const pairs = [];
  const size = 300;
  const threadSize = 6;
  for (let i = 0; i < size; i += 1) {
    const key = 'u' + String(i).padStart(4, '0');
    const thread = Math.floor(i / threadSize);
    units.push({ key, theme: 't' + (thread % 3), textPreview: 'unit ' + key });
    threads[key] = 'th-' + String(thread).padStart(3, '0');
  }
  // Quantized scores keep exact ties frequent, exercising the pinned tie-break.
  // Every pair stays inside one thread, so the pool is theme disjoint and the
  // fast engine splits it by theme.
  for (let i = 0; i < size; i += 1) {
    const gi = Math.floor(i / threadSize);
    for (let j = i + 1; j < size; j += 1) {
      const gj = Math.floor(j / threadSize);
      const keyA = 'u' + String(i).padStart(4, '0');
      const keyB = 'u' + String(j).padStart(4, '0');
      if (gi === gj) {
        pairs.push({ a: keyA, b: keyB, linkScore: 0.9 - 0.01 * ((i * 7 + j * 13) % 3), pairType: 'x' });
      }
    }
  }
  const w = world('equivalence', { units, pairs, threads });
  const base = ['--mode', 'run', '--units', w.units, '--pairs', w.pairs,
    '--threads', w.threads, '--thresholds', '0.9,0.7'];
  for (const linkage of ['complete', 'average']) {
    const refOut = path.join(w.dir, 'reference-' + linkage + '.json');
    const fastOut = path.join(w.dir, 'fast-' + linkage + '.json');
    const ref = run([...base, '--linkage', linkage, '--engine', 'reference', '--out', refOut]);
    assert.equal(ref.status, 0, ref.stderr);
    const fast = run([...base, '--linkage', linkage, '--engine', 'fast', '--out', fastOut]);
    assert.equal(fast.status, 0, fast.stderr);
    assert.deepEqual(fs.readFileSync(fastOut), fs.readFileSync(refOut));
  }
});

test('an npz pair table produces the same receipt as the json pair table', () => {
  const w = world('npz', {
    units: ['a', 'b', 'c', 'd'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.5, pairType: 'x' },
      { a: 'c', b: 'd', linkScore: 0.5, pairType: 'x' },
      { a: 'b', b: 'c', linkScore: 0.25, pairType: 'x' },
    ],
    threads: { a: 't1', b: 't1', c: 't2', d: 't2' },
  });
  const npzFile = path.join(w.dir, 'pairs.npz');
  const helper = path.join(w.dir, 'mk-pairs-npz.py');
  fs.writeFileSync(helper, [
    'import sys',
    'import numpy as np',
    "keys = np.asarray(['a', 'b', 'c', 'd'])",
    'a = np.asarray([0, 2, 1], dtype=np.int32)',
    'b = np.asarray([1, 3, 2], dtype=np.int32)',
    'score = np.asarray([0.5, 0.5, 0.25], dtype=np.float32)',
    'np.savez(sys.argv[1], unitKeys=keys, a=a, b=b, linkScore=score)',
  ].join('\n'));
  const made = spawnSync(PYTHON, [helper, npzFile], { cwd: ROOT, encoding: 'utf8' });
  assert.equal(made.status, 0, made.stderr);
  const base = ['--mode', 'run', '--units', w.units, '--threads', w.threads,
    '--engine', 'fast', '--thresholds', '0.4'];
  const jsonOut = path.join(w.dir, 'json-receipt.json');
  const npzOut = path.join(w.dir, 'npz-receipt.json');
  const jsonRun = run([...base, '--pairs', w.pairs, '--out', jsonOut]);
  assert.equal(jsonRun.status, 0, jsonRun.stderr);
  const npzRun = run([...base, '--pairs', npzFile, '--out', npzOut]);
  assert.equal(npzRun.status, 0, npzRun.stderr);
  assert.deepEqual(fs.readFileSync(npzOut), fs.readFileSync(jsonOut));
});

test('two runs against the same inputs are byte-identical', () => {
  const w = world('determinism', {
    units: ['a', 'b', 'c'].map((k) => ({ key: k, theme: 't', textPreview: k })),
    pairs: [
      { a: 'a', b: 'b', linkScore: 0.9, pairType: 'x', sameThread: true },
      { a: 'b', b: 'c', linkScore: 0.7, pairType: 'x', sameThread: false },
    ],
    threads: { a: 't1', b: 't1', c: 't2' },
  });
  assert.equal(runMode(w, ['--thresholds', '0.5']).status, 0);
  const a = fs.readFileSync(w.out);
  assert.equal(runMode(w, ['--thresholds', '0.5']).status, 0);
  assert.deepEqual(fs.readFileSync(w.out), a);
});
