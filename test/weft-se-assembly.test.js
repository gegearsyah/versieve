import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the Stack Exchange two-arm assembly module and its thin
// corpus scorer (issue #83, Lane 2). Runs the Python CLIs against synthetic
// corpus directories in the OS temp dir, so the committed corpus and any GPU
// are never touched. Expected values are worked by hand.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ASSEMBLY = path.join(ROOT, 'scripts', 'build-weft-se-assembly.py');
const SCORER = path.join(ROOT, 'scripts', 'score-weft-se-corpus.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (script, args) => spawnSync(PYTHON, [script, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());
const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

// Write an npz pair table (unitKeys/a/b/linkScore) with numpy, matching the
// schema prepare-weft-hierarchy-inputs.py emits and the assembly consumes.
function writeNpz(file, unitKeys, pairs) {
  const script = [
    'import json, sys, numpy as np',
    'd = json.load(open(sys.argv[1], encoding="utf-8"))',
    'a = np.array([p["a"] for p in d["pairs"]], dtype=np.int32)',
    'b = np.array([p["b"] for p in d["pairs"]], dtype=np.int32)',
    's = np.array([p["score"] for p in d["pairs"]], dtype=np.float32)',
    'np.savez(sys.argv[2], unitKeys=np.array(d["unitKeys"]), a=a, b=b, linkScore=s)',
  ].join('\n');
  const jsonFile = file + '.input.json';
  fs.writeFileSync(jsonFile, JSON.stringify({ unitKeys, pairs }));
  const r = spawnSync(PYTHON, ['-c', script, jsonFile, file], { encoding: 'utf8' });
  assert.equal(r.status, 0, r.stderr);
}

// A synthetic corpus directory holding units/threads/splits/receipt.
// spec.units: [{ key, theme, thread, side: 'train'|'eval', type?, text?, createdAt? }]
function assemblyWorld(name, spec) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-assembly-' + name + '-'));
  const units = {};
  const threadUnits = {};
  for (const u of spec.units) {
    units[u.key] = {
      key: u.key,
      type: u.type || 'question',
      text: u.text === undefined ? 'body ' + u.key : u.text,
      userId: null,
      createdAt: u.createdAt === undefined ? null : u.createdAt,
      parentKey: null,
      thread: u.thread,
      theme: u.theme,
      score: 0,
    };
    (threadUnits[u.thread] = threadUnits[u.thread] || []).push(u.key);
  }
  const threads = {};
  const evalThreadKeys = [];
  const trainThreadKeys = [];
  for (const t of spec.units) {
    if (threads[t.thread]) continue;
    const keys = threadUnits[t.thread].slice().sort();
    threads[t.thread] = {
      theme: t.theme, questionKey: t.thread, unitKeys: keys,
      answerCount: 0, eval: t.side === 'eval',
    };
    (t.side === 'eval' ? evalThreadKeys : trainThreadKeys).push(t.thread);
  }
  const splits = {
    evalThreadKeys: evalThreadKeys.slice().sort(),
    trainThreadKeys: trainThreadKeys.slice().sort(),
    exemptUserIds: [],
    achievedEvalUnitShare: 0.5,
  };
  const write = (file, value) => fs.writeFileSync(
    path.join(dir, file), JSON.stringify(value, null, 2) + '\n');
  write('units.json', units);
  write('threads.json', threads);
  write('splits.json', splits);
  write('receipt.json', { kind: 'weft-se-corpus-v1', seed: 20261130, counts: {}, gates: {} });
  return { dir, out: path.join(dir, 'out'), npz: path.join(dir, 'pairs.npz'),
    units, threads, splits };
}

const runAssembly = (w, extra = []) => run(ASSEMBLY, [
  '--corpus-dir', w.dir, '--pairs-npz', w.npz, '--out', w.out, ...extra]);
const readJson = (w, name) => JSON.parse(fs.readFileSync(path.join(w.out, name), 'utf8'));
const readJsonl = (w, name) => fs.readFileSync(path.join(w.out, name), 'utf8')
  .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));

// Pieces are "## <theme> / <type>\n<text>\n\n" and unit text is single-line in
// the corpus contract, so a document splits back into pieces at every header.
const piecesOf = (text) => text.split(/(?=^## )/m).filter(Boolean);
const pieceCounts = (docs) => {
  const counts = new Map();
  for (const doc of docs) {
    for (const piece of piecesOf(doc.text)) {
      counts.set(piece, (counts.get(piece) || 0) + 1);
    }
  }
  return counts;
};

const formatPiece = (theme, type, text) => '## ' + theme + ' / ' + type + '\n' + text + '\n\n';

// --- Cycle 1: weft grouping by link score, never by thread -----------------

const groupingWorld = () => {
  const w = assemblyWorld('group', {
    units: [
      // u1/u2 sit in different threads but are strongly linked.
      { key: 'u1', theme: 't', thread: 'thB', side: 'train', createdAt: '2020-01-01' },
      { key: 'u2', theme: 't', thread: 'thC', side: 'train', createdAt: '2020-01-02' },
      // u3/u4 share a thread but are unlinked, so they must not merge.
      { key: 'u3', theme: 't', thread: 'thA', side: 'train', createdAt: '2020-01-03' },
      { key: 'u4', theme: 't', thread: 'thA', side: 'train', createdAt: '2020-01-04' },
    ],
  });
  writeNpz(w.npz, ['u1', 'u2', 'u3', 'u4'], [
    { a: 0, b: 1, score: 0.9 },
    { a: 1, b: 2, score: 0.5 },
    { a: 0, b: 3, score: 0.5 },
  ]);
  return w;
};

test('weft groups linked units across threads and separates unlinked same-thread units', () => {
  const w = groupingWorld();
  const r = runAssembly(w, ['--threshold', '0.7', '--chunk-tokens', '1024']);
  assert.equal(r.status, 0, r.stderr);
  const docs = readJsonl(w, 'weft-documents.jsonl');
  assert.equal(docs.length, 3);
  assert.equal(docs[0].text, formatPiece('t', 'question', 'body u1')
    + formatPiece('t', 'question', 'body u2'));
  assert.equal(docs[1].text, formatPiece('t', 'question', 'body u3'));
  assert.equal(docs[2].text, formatPiece('t', 'question', 'body u4'));
});

test('a pair scoring exactly the threshold is linked (>= boundary)', () => {
  const w = assemblyWorld('boundary', {
    units: [
      { key: 'u1', theme: 't', thread: 'thB', side: 'train', createdAt: '2020-01-01' },
      { key: 'u2', theme: 't', thread: 'thC', side: 'train', createdAt: '2020-01-02' },
    ],
  });
  writeNpz(w.npz, ['u1', 'u2'], [{ a: 0, b: 1, score: 0.5 }]);
  const at = runAssembly(w, ['--threshold', '0.5']);
  assert.equal(at.status, 0, at.stderr);
  const merged = readJsonl(w, 'weft-documents.jsonl');
  assert.equal(merged.length, 1);
  assert.equal(merged[0].text, formatPiece('t', 'question', 'body u1')
    + formatPiece('t', 'question', 'body u2'));
  // Just above 0.5 the pair drops, leaving both units single.
  const above = runAssembly(w, ['--threshold', '0.5000001']);
  assert.equal(above.status, 0, above.stderr);
  assert.equal(readJsonl(w, 'weft-documents.jsonl').length, 2);
});

// --- Cycle 1b: complete linkage refuses a chaining merge -------------------

test('complete linkage does not chain three threads through single high edges', () => {
  const w = assemblyWorld('chain', {
    units: [
      { key: 'a', theme: 't', thread: 'thA', side: 'train', createdAt: '2020-01-01' },
      { key: 'b', theme: 't', thread: 'thB', side: 'train', createdAt: '2020-01-02' },
      { key: 'c', theme: 't', thread: 'thC', side: 'train', createdAt: '2020-01-03' },
    ],
  });
  // Single linkage would chain a-b-c across the two high edges. Complete
  // linkage merges a-b, then refuses b-c because the a-c cross pair is low.
  writeNpz(w.npz, ['a', 'b', 'c'], [
    { a: 0, b: 1, score: 0.9 },
    { a: 1, b: 2, score: 0.9 },
    { a: 0, b: 2, score: 0.1 },
  ]);
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 0, r.stderr);
  const docs = readJsonl(w, 'weft-documents.jsonl');
  assert.equal(docs.length, 2);
  assert.equal(docs[0].text, formatPiece('t', 'question', 'body a')
    + formatPiece('t', 'question', 'body b'));
  assert.equal(docs[1].text, formatPiece('t', 'question', 'body c'));
  assert.equal(readJson(w, 'receipt.json').linkage, 'complete');
});

// --- Cycle 2: over-budget groups split at unit boundaries ------------------

test('an over-budget group splits into consecutive documents at unit boundaries', () => {
  const w = assemblyWorld('split', {
    units: [
      { key: 'u1', theme: 't', thread: 'th1', side: 'train', text: 'a'.repeat(400), createdAt: '2020-01-01' },
      { key: 'u2', theme: 't', thread: 'th2', side: 'train', text: 'b'.repeat(400), createdAt: '2020-01-02' },
      { key: 'u3', theme: 't', thread: 'th3', side: 'train', text: 'c'.repeat(8), createdAt: '2020-01-03' },
    ],
  });
  writeNpz(w.npz, ['u1', 'u2', 'u3'], [
    { a: 0, b: 1, score: 0.9 }, { a: 1, b: 2, score: 0.9 }, { a: 0, b: 2, score: 0.9 },
  ]);
  // Each 400-char text formats to a 418-char piece, 104 tokens at chars//4; the
  // 8-char text is 26 chars, 6 tokens. Budget 200 keeps u1 whole, then starts a
  // new document for u2(104)+u3(6)=110.
  const r = runAssembly(w, ['--threshold', '0.7', '--chunk-tokens', '200']);
  assert.equal(r.status, 0, r.stderr);
  const docs = readJsonl(w, 'weft-documents.jsonl');
  assert.equal(docs.length, 2);
  assert.equal(docs[0].text, formatPiece('t', 'question', 'a'.repeat(400)));
  assert.equal(docs[1].text, formatPiece('t', 'question', 'b'.repeat(400))
    + formatPiece('t', 'question', 'c'.repeat(8)));
});

// --- Cycle 3: random arm replays the weft document shape -------------------

test('the random arm replays the weft per-document size sequence', () => {
  const w = assemblyWorld('random', {
    units: [
      { key: 'a1', theme: 't', thread: 'x1', side: 'train', text: 'A'.repeat(20), createdAt: '2020-01-01' },
      { key: 'a2', theme: 't', thread: 'x2', side: 'train', text: 'B'.repeat(20), createdAt: '2020-01-02' },
      { key: 'b1', theme: 't', thread: 'y1', side: 'train', text: 'C'.repeat(20), createdAt: '2020-01-03' },
      { key: 'b2', theme: 't', thread: 'y2', side: 'train', text: 'D'.repeat(20), createdAt: '2020-01-04' },
    ],
  });
  writeNpz(w.npz, ['a1', 'a2', 'b1', 'b2'], [
    { a: 0, b: 1, score: 0.9 }, { a: 2, b: 3, score: 0.9 },
  ]);
  const r = runAssembly(w, ['--threshold', '0.7', '--chunk-tokens', '1024']);
  assert.equal(r.status, 0, r.stderr);
  const weft = readJsonl(w, 'weft-documents.jsonl');
  const random = readJsonl(w, 'random-documents.jsonl');
  // Weft: two components of two equal-length units -> two documents.
  assert.equal(weft.length, 2);
  assert.deepEqual(weft.map((d) => piecesOf(d.text).length), [2, 2]);
  // Random: same document count and same per-document unit counts, and because
  // every piece is the same length, the same char-count sequence.
  assert.equal(random.length, weft.length);
  assert.deepEqual(random.map((d) => piecesOf(d.text).length), [2, 2]);
  assert.deepEqual(random.map((d) => d.text.length), weft.map((d) => d.text.length));
  // The multiset of units is preserved exactly once across the random arm.
  const counts = pieceCounts(random);
  for (const key of ['A', 'B', 'C', 'D']) {
    assert.equal(counts.get(formatPiece('t', 'question', key.repeat(20))), 1);
  }
});

// --- Cycle 3b: theme-control arm never mixes themes ------------------------

const themeOfPiece = (piece) => piece.split(' / ')[0].slice('## '.length);

test('the theme-control arm groups by theme only and never mixes themes', () => {
  const w = assemblyWorld('theme-control', {
    units: [
      { key: 'a1', theme: 'alpha', thread: 'a1', side: 'train', text: 'alpha one', createdAt: '2020-01-01' },
      { key: 'a2', theme: 'alpha', thread: 'a2', side: 'train', text: 'alpha two', createdAt: '2020-01-02' },
      { key: 'a3', theme: 'alpha', thread: 'a3', side: 'train', text: 'alpha three', createdAt: '2020-01-03' },
      { key: 'b1', theme: 'beta', thread: 'b1', side: 'train', text: 'beta one', createdAt: '2020-01-04' },
      { key: 'b2', theme: 'beta', thread: 'b2', side: 'train', text: 'beta two', createdAt: '2020-01-05' },
      { key: 'b3', theme: 'beta', thread: 'b3', side: 'train', text: 'beta three', createdAt: '2020-01-06' },
    ],
  });
  // Link a1-a2 and b1-b2 only; a3 and b3 stay single. The weft arm therefore
  // emits four documents in the order alpha,alpha,beta,beta with unit counts
  // [2,1,2,1], and the theme-control arm replays that same shape.
  writeNpz(w.npz, ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'], [
    { a: 0, b: 1, score: 0.9 }, { a: 3, b: 4, score: 0.9 },
  ]);
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 0, r.stderr);
  const weft = readJsonl(w, 'weft-documents.jsonl');
  const random = readJsonl(w, 'random-documents.jsonl');
  const control = readJsonl(w, 'theme-control-documents.jsonl');
  assert.deepEqual([weft.length, random.length, control.length], [4, 4, 4]);
  assert.deepEqual(control.map((d) => piecesOf(d.text).length), [2, 1, 2, 1]);
  // Every theme-control document stays inside one theme, and the theme order is
  // the theme field order of the weft documents, never linker linkage.
  const themesPerDoc = control.map((d) => [...new Set(piecesOf(d.text).map(themeOfPiece))]);
  for (const themes of themesPerDoc) assert.equal(themes.length, 1);
  assert.deepEqual(themesPerDoc.map((themes) => themes[0]),
    ['alpha', 'alpha', 'beta', 'beta']);
  // The three documents of each theme together hold every unit of that theme once.
  const counts = pieceCounts(control);
  assert.equal(counts.size, 6);
  assert.equal([...counts.values()].every((n) => n === 1), true);
});

// --- Cycle 4: train-side only, eval units never leak -----------------------

const leakWorld = () => {
  const w = assemblyWorld('leak', {
    units: [
      { key: 'u1', theme: 't', thread: 'train-th', side: 'train', text: 'SECRET-EVAL-FREE-A' },
      { key: 'u2', theme: 't', thread: 'train-th', side: 'train', text: 'SECRET-EVAL-FREE-B' },
      { key: 'e1', theme: 't', thread: 'eval-th', side: 'eval', text: 'EVAL-MARKER-1' },
      { key: 'e2', theme: 't', thread: 'eval-th', side: 'eval', text: 'EVAL-MARKER-2' },
    ],
  });
  writeNpz(w.npz, ['u1', 'u2', 'e1', 'e2'], [
    { a: 0, b: 1, score: 0.9 }, { a: 0, b: 2, score: 0.9 }, { a: 2, b: 3, score: 0.9 },
  ]);
  return w;
};

test('eval-thread units are excluded from both arms', () => {
  const w = leakWorld();
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 0, r.stderr);
  for (const name of ['weft-documents.jsonl', 'random-documents.jsonl']) {
    const raw = fs.readFileSync(path.join(w.out, name), 'utf8');
    assert.ok(!raw.includes('EVAL-MARKER-1'), name);
    assert.ok(!raw.includes('EVAL-MARKER-2'), name);
  }
  const receipt = readJson(w, 'receipt.json');
  assert.equal(receipt.counts.weft.units, 2);
  assert.equal(receipt.counts.random.units, 2);
  assert.equal(receipt.gates.evalUnitsExcluded, true);
});

test('overlapping split sides fail closed and write nothing', () => {
  const w = leakWorld();
  // Corrupt the split so the train thread is also listed as eval.
  const splits = JSON.parse(fs.readFileSync(path.join(w.dir, 'splits.json'), 'utf8'));
  splits.evalThreadKeys = [...new Set([...splits.evalThreadKeys, 'train-th'])].sort();
  fs.writeFileSync(path.join(w.dir, 'splits.json'), JSON.stringify(splits, null, 2) + '\n');
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_ASSEMBLY_SPLIT_OVERLAP');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
});

// --- Cycle 5: multiset equality gate ---------------------------------------

test('all three arms carry the identical unit multiset', () => {
  const w = leakWorld();
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 0, r.stderr);
  const weft = pieceCounts(readJsonl(w, 'weft-documents.jsonl'));
  const random = pieceCounts(readJsonl(w, 'random-documents.jsonl'));
  const control = pieceCounts(readJsonl(w, 'theme-control-documents.jsonl'));
  const sorted = (counts) => [...counts.entries()].sort();
  assert.deepEqual(sorted(random), sorted(weft));
  assert.deepEqual(sorted(control), sorted(weft));
  assert.equal(weft.size, 2);
  assert.equal(readJson(w, 'receipt.json').gates.unitMultisetEqual, true);
});

test('unit text beginning with a header token still parses and passes the gates', () => {
  const w = assemblyWorld('headertext', {
    units: [
      { key: 'u1', theme: 't', thread: 'a', side: 'train',
        text: '## not a header', createdAt: '2020-01-01' },
      { key: 'u2', theme: 't', thread: 'b', side: 'train',
        text: 'plain', createdAt: '2020-01-02' },
    ],
  });
  writeNpz(w.npz, ['u1', 'u2'], [{ a: 0, b: 1, score: 0.9 }]);
  const r = runAssembly(w, ['--threshold', '0.7']);
  assert.equal(r.status, 0, r.stderr);
  assert.equal(readJson(w, 'receipt.json').gates.unitMultisetEqual, true);
  const docs = readJsonl(w, 'weft-documents.jsonl');
  assert.equal(docs.length, 1);
  assert.ok(docs[0].text.includes('## not a header'));
});

// --- Cycle 6: byte-identical determinism ----------------------------------

const determinismWorld = () => {
  // Six units in three linked pairs: the random arm shuffles six distinct texts
  // into three size-two documents, so an unseeded shuffle is caught reliably.
  const units = [];
  for (let i = 0; i < 6; i += 1) {
    units.push({ key: 'u' + i, theme: 't', thread: 'th' + i, side: 'train',
      createdAt: '2020-01-0' + (i + 1) });
  }
  const w = assemblyWorld('determinism', { units });
  writeNpz(w.npz, units.map((u) => u.key), [
    { a: 0, b: 1, score: 0.9 }, { a: 2, b: 3, score: 0.9 }, { a: 4, b: 5, score: 0.9 },
  ]);
  return w;
};

test('two seeded runs are byte-identical', () => {
  const w = determinismWorld();
  const args = ['--threshold', '0.7', '--seed', '20261130'];
  assert.equal(runAssembly(w, args).status, 0);
  const initial = {};
  for (const name of ['weft-documents.jsonl', 'random-documents.jsonl',
    'theme-control-documents.jsonl', 'receipt.json']) {
    initial[name] = fs.readFileSync(path.join(w.out, name));
  }
  assert.equal(runAssembly(w, args).status, 0);
  for (const name of Object.keys(initial)) {
    assert.deepEqual(fs.readFileSync(path.join(w.out, name)), initial[name], name);
  }
});

// --- Cycle 7: receipt schema, hashes, no text -----------------------------

test('the receipt records hashes, counts and gates but no unit text', () => {
  const w = leakWorld();
  const r = runAssembly(w, ['--threshold', '0.7', '--chunk-tokens', '512', '--seed', '7']);
  assert.equal(r.status, 0, r.stderr);
  const raw = fs.readFileSync(path.join(w.out, 'receipt.json'), 'utf8');
  assert.ok(!raw.includes('EVAL-MARKER'), 'the receipt must not carry eval text');
  assert.ok(!raw.includes('SECRET-EVAL-FREE'), 'the receipt must not carry unit text');
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  const receipt = JSON.parse(raw);
  assert.equal(receipt.kind, 'weft-se-assembly-v1');
  assert.equal(receipt.seed, 7);
  assert.equal(receipt.threshold, 0.7);
  assert.equal(receipt.linkage, 'complete');
  assert.equal(receipt.refusedMerges, 0);
  assert.equal(receipt.chunkTokens, 512);
  assert.equal(receipt.args.threshold, 0.7);
  assert.equal(receipt.args.chunkTokens, 512);
  assert.equal(receipt.corpusReceiptSha256, sha256(path.join(w.dir, 'receipt.json')));
  assert.equal(receipt.pairsNpzSha256, sha256(w.npz));
  assert.equal(typeof receipt.tokenization, 'string');
  assert.equal(receipt.armCount, 3);
  for (const arm of ['weft', 'random', 'theme-control']) {
    for (const field of ['documents', 'units', 'chars']) {
      assert.equal(typeof receipt.counts[arm][field], 'number', arm + '.' + field);
    }
  }
  assert.equal(receipt.counts.weft.units, 2);
  assert.equal(receipt.counts.weft.documents, 1);
  assert.equal(receipt.counts['theme-control'].units, 2);
  assert.equal(receipt.counts['theme-control'].documents, 1);
  for (const field of ['components', 'singles', 'sizeMin', 'sizeMedian', 'sizeMax']) {
    assert.equal(typeof receipt.groupStats[field], 'number', field);
  }
  assert.equal(receipt.groupStats.components, 1);
  assert.equal(receipt.groupStats.singles, 0);
  for (const gate of ['unitMultisetEqual', 'evalUnitsExcluded', 'documentShapeEqual',
    'themeCoherent']) {
    assert.equal(receipt.gates[gate], true, gate);
  }
});

// --- Scorer: plan mode and fail-closed guards (no torch) ------------------

function scorerWorld(name, spec) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-scores-' + name + '-'));
  const units = {};
  for (const u of spec.units) {
    units[u.key] = {
      key: u.key, type: 'question', text: 'body ' + u.key, userId: null,
      createdAt: null, parentKey: null, thread: 'th-' + u.key, theme: u.theme, score: 0,
    };
  }
  const write = (file, value) => fs.writeFileSync(
    path.join(dir, file), JSON.stringify(value, null, 2) + '\n');
  write('units.json', units);
  write('receipt.json', { kind: 'weft-se-corpus-v1', seed: 20261130, counts: {}, gates: {} });
  return { dir, out: path.join(dir, 'scores'), npz: path.join(dir, 'scores', 'pairs.npz') };
}

test('the scorer plan counts every same-theme pair without touching the GPU', () => {
  const w = scorerWorld('plan', {
    units: [
      { key: 'u1', theme: 'alpha' }, { key: 'u2', theme: 'alpha' },
      { key: 'u3', theme: 'alpha' }, { key: 'u4', theme: 'beta' },
      { key: 'u5', theme: 'beta' },
    ],
  });
  const r = run(SCORER, ['--corpus-dir', w.dir, '--model-dir', path.join(w.dir, 'no-model'),
    '--out', w.npz, '--mode', 'plan']);
  assert.equal(r.status, 0, r.stderr);
  const plan = lastJson(r.stdout);
  assert.equal(plan.kind, 'weft-se-scores-plan');
  assert.equal(plan.mode, 'plan');
  assert.equal(plan.unitCount, 5);
  assert.equal(plan.themeCount, 2);
  // alpha: 3 choose 2 = 3; beta: 2 choose 2 = 1.
  assert.equal(plan.pairCount, 4);
  assert.equal(plan.perTheme.alpha.pairs, 3);
  assert.equal(plan.perTheme.beta.pairs, 1);
  assert.equal(fs.existsSync(w.npz), false);
});

test('a missing model artifact fails closed and writes nothing', () => {
  const w = scorerWorld('missing', {
    units: [{ key: 'u1', theme: 'alpha' }, { key: 'u2', theme: 'alpha' }],
  });
  const modelDir = path.join(w.dir, 'model');
  fs.mkdirSync(modelDir, { recursive: true });
  const r = run(SCORER, ['--corpus-dir', w.dir, '--model-dir', modelDir, '--out', w.npz]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_SCORES_MODEL_DIR_MISSING');
  assert.equal(fs.existsSync(w.npz), false);
  assert.equal(fs.existsSync(path.join(w.out, 'pairs-receipt.json')), false);
});

test('a non-specialist manifest kind fails closed', () => {
  const w = scorerWorld('kind', {
    units: [{ key: 'u1', theme: 'alpha' }, { key: 'u2', theme: 'alpha' }],
  });
  const modelDir = path.join(w.dir, 'model');
  fs.mkdirSync(modelDir, { recursive: true });
  fs.writeFileSync(path.join(modelDir, 'model.pt'), 'not-a-real-checkpoint');
  fs.writeFileSync(path.join(modelDir, 'manifest.json'),
    JSON.stringify({ kind: 'some-other-model' }) + '\n');
  const r = run(SCORER, ['--corpus-dir', w.dir, '--model-dir', modelDir, '--out', w.npz]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_SCORES_MANIFEST_KIND_MISMATCH');
  assert.equal(fs.existsSync(w.npz), false);
});
