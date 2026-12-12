import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the Stack Exchange pair compiler (issue #83): runs as a
// child process against synthetic corpus directories in the OS temp dir, so the
// committed corpus is never touched. Expected pair sets are worked by hand.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'build-weft-se-pairs.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());
const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

// A synthetic corpus directory holding the four files the builder consumes.
// spec.threads: [{ key, theme, side: 'train'|'eval', units: [{ key, text? }] }]
function corpusWorld(name, spec) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-pairs-' + name + '-'));
  const units = {};
  const threads = {};
  for (const t of spec.threads) {
    for (const u of t.units) {
      units[u.key] = {
        key: u.key,
        type: 'question',
        text: u.text === undefined ? 'body ' + u.key : u.text,
        userId: null,
        createdAt: null,
        parentKey: null,
        thread: t.key,
        theme: t.theme,
        score: 0,
      };
    }
    threads[t.key] = {
      theme: t.theme,
      questionKey: t.key,
      unitKeys: t.units.map((u) => u.key).sort(),
      answerCount: 0,
      eval: t.side === 'eval',
    };
  }
  const splits = {
    evalThreadKeys: spec.threads.filter((t) => t.side === 'eval').map((t) => t.key).sort(),
    trainThreadKeys: spec.threads.filter((t) => t.side === 'train').map((t) => t.key).sort(),
    exemptUserIds: [],
    achievedEvalUnitShare: 0.1,
  };
  const receipt = { kind: 'weft-se-corpus-v1', seed: 20261130, counts: {}, gates: {} };
  const write = (file, value) => fs.writeFileSync(
    path.join(dir, file), JSON.stringify(value, null, 2) + '\n');
  write('units.json', units);
  write('threads.json', threads);
  write('splits.json', splits);
  write('receipt.json', receipt);
  return { dir, out: path.join(dir, 'out'), units, threads, splits, receipt };
}

const runWorld = (w, extra = []) => run(['--corpus-dir', w.dir, '--out', w.out, ...extra]);
const readJson = (w, name) => JSON.parse(fs.readFileSync(path.join(w.out, name), 'utf8'));
const readJsonl = (w, name) => fs.readFileSync(path.join(w.out, name), 'utf8')
  .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
const keyOfText = (text) => text.slice('body '.length);

// Two themes on both sides so every pair type has a non-empty pool: alpha has
// two threads per side (same-theme negatives), beta one, and the sides never
// share a thread.
const allTypes = () => corpusWorld('all-types', {
  threads: [
    { key: 't1', theme: 'alpha', side: 'train', units: [{ key: 'u01' }, { key: 'u02' }] },
    { key: 't2', theme: 'alpha', side: 'train', units: [{ key: 'u03' }, { key: 'u04' }] },
    { key: 't3', theme: 'beta', side: 'train', units: [{ key: 'u05' }, { key: 'u06' }] },
    { key: 't4', theme: 'alpha', side: 'eval', units: [{ key: 'u07' }, { key: 'u08' }] },
    { key: 't5', theme: 'beta', side: 'eval', units: [{ key: 'u09' }, { key: 'u10' }] },
    { key: 't6', theme: 'alpha', side: 'eval', units: [{ key: 'u11' }, { key: 'u12' }] },
  ],
});

const pairKeys = (row) => [keyOfText(row.textA), keyOfText(row.textB)];
const sortedPairs = (rows) => rows.map(pairKeys)
  .map((pair) => [...pair].sort().join('/')).sort();

// --- Cycle 1: all three pair types on a hand-worked fixture --------------

test('the three pair types are correct on a hand-worked fixture', () => {
  const w = allTypes();
  const r = runWorld(w, ['--pairs-per-type', '1000', '--eval-pairs-per-type', '1000']);
  assert.equal(r.status, 0, r.stderr);

  const train = readJsonl(w, 'train.jsonl');
  const evalRows = readJsonl(w, 'eval.jsonl');
  const byType = (rows, type) => rows.filter((row) => row.pairType === type);

  const trainPositive = byType(train, 'se-same-thread-positive');
  const trainSameTheme = byType(train, 'se-same-theme-different-thread-negative');
  const trainDifferentTheme = byType(train, 'se-different-theme-negative');
  const evalPositive = byType(evalRows, 'se-same-thread-positive');
  const evalSameTheme = byType(evalRows, 'se-same-theme-different-thread-negative');
  const evalDifferentTheme = byType(evalRows, 'se-different-theme-negative');

  assert.deepEqual(sortedPairs(trainPositive),
    ['u01/u02', 'u03/u04', 'u05/u06']);
  assert.deepEqual(sortedPairs(trainSameTheme),
    ['u01/u03', 'u01/u04', 'u02/u03', 'u02/u04']);
  assert.deepEqual(sortedPairs(trainDifferentTheme),
    ['u01/u05', 'u01/u06', 'u02/u05', 'u02/u06',
      'u03/u05', 'u03/u06', 'u04/u05', 'u04/u06']);

  assert.deepEqual(sortedPairs(evalPositive),
    ['u07/u08', 'u09/u10', 'u11/u12']);
  assert.deepEqual(sortedPairs(evalSameTheme),
    ['u07/u11', 'u07/u12', 'u08/u11', 'u08/u12']);
  assert.deepEqual(sortedPairs(evalDifferentTheme),
    ['u07/u09', 'u07/u10', 'u08/u09', 'u08/u10',
      'u09/u11', 'u09/u12', 'u10/u11', 'u10/u12']);

  for (const row of [...trainPositive, ...evalPositive]) {
    assert.equal(row.label, 'positive');
    assert.equal(row.provenance.themes[0], row.provenance.themes[1]);
  }
  for (const row of [...trainSameTheme, ...evalSameTheme]) {
    assert.equal(row.label, 'negative');
    assert.deepEqual(row.provenance.themes, ['alpha', 'alpha']);
  }
  for (const row of trainDifferentTheme) assert.equal(row.label, 'negative');
  for (const row of evalDifferentTheme) assert.equal(row.label, 'negative');
});

// --- Cycle 2: train/eval thread separation ------------------------------

test('no train pair references an eval unit and vice versa', () => {
  const w = allTypes();
  const r = runWorld(w, ['--pairs-per-type', '1000', '--eval-pairs-per-type', '1000']);
  assert.equal(r.status, 0, r.stderr);
  const threadSide = new Map();
  for (const key of w.splits.trainThreadKeys) threadSide.set(key, 'train');
  for (const key of w.splits.evalThreadKeys) threadSide.set(key, 'eval');
  const referenced = { train: new Set(), eval: new Set() };
  for (const side of ['train', 'eval']) {
    for (const row of readJsonl(w, side + '.jsonl')) {
      for (const key of pairKeys(row)) {
        referenced[side].add(key);
        assert.equal(threadSide.get(w.units[key].thread), side, key + ' leaked to ' + side);
      }
    }
  }
  const overlap = [...referenced.train].filter((key) => referenced.eval.has(key));
  assert.deepEqual(overlap, []);
  assert.equal(readJson(w, 'receipt.json').gates.threadSplitClean, true);
});

// --- Cycle 3: cap enforcement without replacement -----------------------

const capsWorld = () => corpusWorld('caps', {
  threads: [
    { key: 'a', theme: 'x', side: 'train', units: [1, 2, 3, 4, 5, 6].map((n) => ({ key: 'a' + n })) },
    { key: 'b', theme: 'x', side: 'train', units: [1, 2, 3, 4, 5, 6].map((n) => ({ key: 'b' + n })) },
    { key: 'c', theme: 'y', side: 'train', units: [{ key: 'c1' }, { key: 'c2' }] },
    { key: 'd', theme: 'x', side: 'eval', units: [1, 2, 3, 4, 5, 6].map((n) => ({ key: 'd' + n })) },
    { key: 'e', theme: 'x', side: 'eval', units: [1, 2, 3, 4, 5, 6].map((n) => ({ key: 'e' + n })) },
    { key: 'f', theme: 'y', side: 'eval', units: [{ key: 'f1' }, { key: 'f2' }] },
  ],
});

test('a pool larger than the cap yields exactly the cap, without duplicates', () => {
  const w = capsWorld();
  const r = runWorld(w, ['--pairs-per-type', '5', '--eval-pairs-per-type', '5']);
  assert.equal(r.status, 0, r.stderr);
  const types = ['se-same-thread-positive',
    'se-same-theme-different-thread-negative', 'se-different-theme-negative'];
  for (const side of ['train', 'eval']) {
    const rows = readJsonl(w, side + '.jsonl');
    for (const type of types) {
      const typed = rows.filter((row) => row.pairType === type);
      assert.equal(typed.length, 5, side + ' ' + type);
      const seen = new Set(typed.map((row) => sortedPairs([row])[0]));
      assert.equal(seen.size, 5, side + ' ' + type + ' duplicates');
      for (const row of typed) {
        const [a, b] = pairKeys(row);
        const ua = w.units[a];
        const ub = w.units[b];
        if (type === 'se-same-thread-positive') assert.equal(ua.thread, ub.thread);
        if (type === 'se-same-theme-different-thread-negative') {
          assert.equal(ua.theme, ub.theme);
          assert.notEqual(ua.thread, ub.thread);
        }
        if (type === 'se-different-theme-negative') assert.notEqual(ua.theme, ub.theme);
      }
    }
  }
});

// --- Cycle 4: pool shortfall is recorded, not fatal ---------------------

test('a pool smaller than the cap records the shortfall and still succeeds', () => {
  const w = allTypes();
  const r = runWorld(w, ['--pairs-per-type', '100', '--eval-pairs-per-type', '100']);
  assert.equal(r.status, 0, r.stderr);
  const receipt = readJson(w, 'receipt.json');
  const expected = {
    'se-same-thread-positive': 3,
    'se-same-theme-different-thread-negative': 4,
    'se-different-theme-negative': 8,
  };
  for (const side of ['train', 'eval']) {
    for (const [type, pool] of Object.entries(expected)) {
      assert.equal(receipt.counts[side][type], pool);
      assert.equal(receipt.poolSizes[side][type], pool);
      assert.equal(receipt.shortfalls[side][type], 100 - pool);
    }
  }
});

// --- Cycle 5: zero pool fails closed ------------------------------------

test('an empty pool for any type fails closed and writes nothing', () => {
  const w = corpusWorld('single-theme', {
    threads: [
      { key: 't1', theme: 'alpha', side: 'train', units: [{ key: 'u01' }, { key: 'u02' }] },
      { key: 't2', theme: 'alpha', side: 'train', units: [{ key: 'u03' }, { key: 'u04' }] },
      { key: 't3', theme: 'alpha', side: 'eval', units: [{ key: 'u05' }, { key: 'u06' }] },
      { key: 't4', theme: 'alpha', side: 'eval', units: [{ key: 'u07' }, { key: 'u08' }] },
    ],
  });
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_PAIRS_EMPTY_POOL');
  for (const name of ['receipt.json', 'train.jsonl', 'eval.jsonl']) {
    assert.equal(fs.existsSync(path.join(w.out, name)), false, name);
  }
});

// --- Cycle 6: byte-identical determinism --------------------------------

test('two seeded runs are byte-identical', () => {
  const w = allTypes();
  const args = ['--pairs-per-type', '2', '--eval-pairs-per-type', '2'];
  assert.equal(runWorld(w, args).status, 0);
  const baseline = {};
  for (const name of ['train.jsonl', 'eval.jsonl', 'receipt.json']) {
    baseline[name] = fs.readFileSync(path.join(w.out, name));
  }
  assert.equal(runWorld(w, args).status, 0);
  for (const name of Object.keys(baseline)) {
    assert.deepEqual(fs.readFileSync(path.join(w.out, name)), baseline[name], name);
  }
});

// --- Cycle 7: receipt schema, corpus hash, no pair text -----------------

test('the receipt records counts, pools, gates and the corpus hash but no text', () => {
  const w = corpusWorld('receipt', {
    threads: [
      { key: 't1', theme: 'alpha', side: 'train', units: [
        { key: 'u01', text: 'SECRET-TEXT-MARKER' }, { key: 'u02' }] },
      { key: 't2', theme: 'alpha', side: 'train', units: [{ key: 'u03' }, { key: 'u04' }] },
      { key: 't3', theme: 'beta', side: 'train', units: [{ key: 'u05' }, { key: 'u06' }] },
      { key: 't4', theme: 'alpha', side: 'eval', units: [{ key: 'u07' }, { key: 'u08' }] },
      { key: 't5', theme: 'beta', side: 'eval', units: [{ key: 'u09' }, { key: 'u10' }] },
      { key: 't6', theme: 'alpha', side: 'eval', units: [{ key: 'u11' }, { key: 'u12' }] },
    ],
  });
  const r = runWorld(w, ['--pairs-per-type', '4', '--eval-pairs-per-type', '4']);
  assert.equal(r.status, 0, r.stderr);
  const raw = fs.readFileSync(path.join(w.out, 'receipt.json'), 'utf8');
  assert.ok(!raw.includes('SECRET-TEXT-MARKER'));
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  const receipt = JSON.parse(raw);
  assert.equal(receipt.kind, 'weft-se-pairs-v1');
  assert.equal(receipt.seed, 20261130);
  assert.equal(receipt.args.pairsPerType, 4);
  assert.equal(receipt.args.evalPairsPerType, 4);
  assert.equal(receipt.corpusReceiptSha256, sha256(path.join(w.dir, 'receipt.json')));
  for (const side of ['train', 'eval']) {
    for (const type of ['se-same-thread-positive',
      'se-same-theme-different-thread-negative', 'se-different-theme-negative']) {
      assert.equal(typeof receipt.counts[side][type], 'number');
      assert.equal(typeof receipt.poolSizes[side][type], 'number');
      assert.equal(typeof receipt.shortfalls[side][type], 'number');
    }
  }
  assert.equal(receipt.counts.train['se-same-thread-positive'], 3);
  assert.equal(receipt.counts.eval['se-different-theme-negative'], 4);
  assert.equal(receipt.gates.threadSplitClean, true);
  assert.equal(receipt.gates.typeInvariantsHold, true);
});

// --- Cycle 8: trainer-format compatibility ------------------------------

test('every emitted row matches the trainer pair contract', () => {
  const w = allTypes();
  const r = runWorld(w, ['--pairs-per-type', '1000', '--eval-pairs-per-type', '1000']);
  assert.equal(r.status, 0, r.stderr);
  const rows = readJsonl(w, 'train.jsonl');
  for (const row of rows) {
    assert.equal(typeof row.id, 'string');
    assert.equal(typeof row.textA, 'string');
    assert.equal(typeof row.textB, 'string');
    assert.ok(row.label === 'positive' || row.label === 'negative');
    assert.equal(typeof row.provenance, 'object');
    assert.ok(Array.isArray(row.provenance.themes));
    assert.equal(row.provenance.themes.length, 2);
    for (const theme of row.provenance.themes) assert.equal(typeof theme, 'string');
    assert.equal(typeof row.pairType, 'string');
  }
  const headRow = rows[0];
  assert.ok(headRow.id.startsWith('train-'));
  assert.equal(typeof headRow.provenance.themes[0], 'string');
});

// --- Cycle 9: same-theme negatives span deep units, not only heads ------
// Each train alpha thread has one head unit (a0/b0/c0, the lowest key) plus
// four deep units, so the cross-thread population is 75 pairs. Under the
// retired round-robin cursor the fifteen pairs it reached before advancing an
// anchor all kept a head unit on the anchor side; uniform sampling has no such
// head bias, so a cap of fifteen must reach deep/deep pairs (fixed seed).
const deepWorld = () => corpusWorld('deep-units', {
  threads: [
    { key: 'a', theme: 'alpha', side: 'train', units: ['a0', 'a1', 'a2', 'a3', 'a4'].map((key) => ({ key })) },
    { key: 'b', theme: 'alpha', side: 'train', units: ['b0', 'b1', 'b2', 'b3', 'b4'].map((key) => ({ key })) },
    { key: 'c', theme: 'alpha', side: 'train', units: ['c0', 'c1', 'c2', 'c3', 'c4'].map((key) => ({ key })) },
    { key: 'd', theme: 'beta', side: 'train', units: ['d0', 'd1', 'd2', 'd3', 'd4'].map((key) => ({ key })) },
    { key: 'f', theme: 'alpha', side: 'eval', units: ['f0', 'f1', 'f2', 'f3', 'f4'].map((key) => ({ key })) },
    { key: 'g', theme: 'alpha', side: 'eval', units: ['g0', 'g1', 'g2', 'g3', 'g4'].map((key) => ({ key })) },
    { key: 'i', theme: 'beta', side: 'eval', units: ['i0', 'i1', 'i2', 'i3', 'i4'].map((key) => ({ key })) },
  ],
});

test('same-theme negatives sample deep units, not only each thread head', () => {
  const w = deepWorld();
  const r = runWorld(w, ['--pairs-per-type', '15', '--eval-pairs-per-type', '15']);
  assert.equal(r.status, 0, r.stderr);
  const sameTheme = readJsonl(w, 'train.jsonl')
    .filter((row) => row.pairType === 'se-same-theme-different-thread-negative');
  assert.equal(sameTheme.length, 15);
  const heads = new Set(['a0', 'b0', 'c0']);
  const deepPairs = sameTheme.filter((row) => pairKeys(row).every((key) => !heads.has(key)));
  assert.ok(deepPairs.length > 0,
    'expected at least one deep/deep pair, got ' + sortedPairs(sameTheme).join(', '));
});
