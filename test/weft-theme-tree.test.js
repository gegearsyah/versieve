import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the theme tree builder: it runs as a child process against
// synthetic worlds in the OS temp dir, so no torch model and no repo data is touched.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'build-weft-theme-tree.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const docKey = (id, text) =>
  id + '#' + crypto.createHash('sha256').update(text, 'utf8').digest('hex').slice(0, 12);
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());

function makeWorld(name, opts = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-theme-' + name + '-'));
  const texts = [];
  for (let g = 0; g < 3; g++)
    for (let d = 0; d < 2; d++)
      for (let k = 0; k < 2; k++)
        texts.push(`Intake ${'abc'[g]}${d}${k}: shipment note ${'abc'[g]}${d}${k} filed in drawer ${g}.`);
  const docId = (i) => 'doc-' + 'abc'[Math.floor(i / 4)] + Math.floor((i % 4) / 2);
  const rows = [];
  for (let i = 0; i < 12; i++) {
    const j = (i + 5) % 12;
    rows.push({ id: 'row-' + i, label: 'negative', textA: texts[i], textB: texts[j],
      provenance: { docIds: [docId(i), docId(j)] } });
  }
  if (opts.missingDoc)
    rows.push({ id: 'row-x', label: 'negative', textA: 'orphan row text', textB: texts[0],
      provenance: { docIds: ['doc-ghost', docId(0)] } });
  const pair = path.join(dir, 'train.jsonl');
  fs.writeFileSync(pair, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
  const docs = ['doc-a0', 'doc-a1', 'doc-b0', 'doc-b1', 'doc-c0', 'doc-c1'].map((id) => ({
    id, format: 'email', department: 'ops', text: 'stored body ' + id,
    theme: 'theme-' + id[4] + (opts.extra && opts.extra[id] ? '-' + opts.extra[id] : ''),
    identities: ['pid-' + id], source: 'synthetic' }));
  const corpus = path.join(dir, 'corpus.json');
  fs.writeFileSync(corpus, JSON.stringify({ docs, links: [] }));
  const cfg = path.join(dir, 'emb-cfg.json');
  fs.writeFileSync(cfg, JSON.stringify({
    docKeys: texts.map((t, i) => docKey(docId(i), t)), perGroup: [4, 4, 4],
    centers: opts.orthogonal ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[1, 0, 0], [0.8, 0.6, 0], [0.7, 0.15, 0.6982]],
    noise: opts.orthogonal ? 0.001 : 0.01, seed: 20261130 }));
  const npz = path.join(dir, 'emb.npz');
  const helper = path.join(dir, 'mk-npz.py');
  fs.writeFileSync(helper, [
    "import json, sys", "import numpy as np",
    "cfg = json.load(open(sys.argv[1], encoding='utf-8'))",
    "rng = np.random.default_rng(cfg['seed'])", "rows = []",
    "for center, n in zip(cfg['centers'], cfg['perGroup']):",
    "    c = np.asarray(center, dtype='float64')",
    "    c = c / np.linalg.norm(c)",
    "    for _ in range(n):",
    "        v = c + rng.normal(scale=cfg['noise'], size=c.shape)",
    "        rows.append(v / np.linalg.norm(v))",
    "np.savez(sys.argv[2], docKeys=np.asarray(cfg['docKeys']), matrix=np.asarray(rows, dtype='float32'))",
    ""].join('\n'));
  assert.equal(spawnSync(PYTHON, [helper, cfg, npz], { cwd: ROOT, encoding: 'utf8' }).status, 0);
  return { dir, pair, corpus, npz, out: path.join(dir, 'tree.json') };
}

const runBuild = (w) => run(['--profile', 'synthetic', '--pair-file', w.pair,
  '--corpus', w.corpus, '--embeddings', w.npz, '--out', w.out]);

test('plan mode prints the plan and exits clean', () => {
  const r = run(['--mode', 'plan']);
  assert.equal(r.status, 0, r.stderr);
  assert.equal(JSON.parse(r.stdout).kind, 'weft-theme-tree-plan');
});

test('the 0.9 rung holds the three vector groups with a complete receipt', () => {
  const w = makeWorld('main');
  const r = runBuild(w);
  assert.equal(r.status, 0, r.stderr);
  assert.deepEqual(JSON.parse(r.stdout), { profile: 'synthetic', clusters: 3, linkage: 'complete', out: w.out });
  const raw = fs.readFileSync(w.out, 'utf8');
  const tree = JSON.parse(raw);
  assert.equal(tree.kind, 'weft-theme-tree-v5');
  assert.equal(tree.seed, 20261130);
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  assert.equal(tree.docUniverse.uniqueTexts, 12);
  assert.equal(tree.docUniverse.uniqueDocIds, 6);
  assert.equal(tree.knownThemes, 3);
  assert.ok(['cuda', 'cpu'].includes(tree.encoder.device));
  assert.equal(tree.linkage.rule, 'fewer single-document clusters at the operative finest level, tie to complete');
  assert.deepEqual(tree.w6Guard, { collapsed: false, operativeFinestLevel: 0, note: '' });
  assert.deepEqual(tree.levels.map((l) => [l.threshold, l.clusterCount, l.singleDocClusters]), [[0.9, 3, 0], [0.75, 2, 0], [0.6, 1, 0]]);
  const letterSets = tree.levels[0].assignments.map((c) => [...new Set(c.map((k) => k[4]))].sort()).sort();
  assert.deepEqual(letterSets, [['a'], ['b'], ['c']]);
  for (const c of tree.levels[0].assignments) for (const k of c) assert.match(k, /^doc-[abc][01]#[0-9a-f]{12}$/);
  assert.deepEqual(tree.operativeLevels, { finest: 0, parent: 1, parentMergeThreshold: 0.75 });
});

test('the stop rule ends the ladder at the no-merge rung (no 0.6 level)', () => {
  const w = makeWorld('stop', { orthogonal: true });
  const r = runBuild(w);
  assert.equal(r.status, 0, r.stderr);
  const tree = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  assert.deepEqual(tree.levels.map((l) => l.threshold), [0.9, 0.75]);
  const statKeys = ['clusterCount', 'distanceThreshold', 'singleDocClusters', 'sizeMin', 'sizeMedian', 'sizeMax', 'threshold'].sort();
  for (const name of ['complete', 'average']) {
    const cand = tree.linkage.candidates[name];
    assert.deepEqual(cand.levels.map((l) => l.threshold), [0.9, 0.75]);
    assert.deepEqual(Object.keys(cand.levels[0]).sort(), statKeys, 'candidate levels carry stats only');
    assert.ok(cand.stoppedAt.includes('0.75'));
  }
  assert.ok('assignments' in tree.levels[0], 'chosen-linkage levels carry assignments');
});

test('a tree whose finest rung collapses below the known theme count fails closed', () => {
  const w = makeWorld('w6', { extra: { 'doc-a0': 'x' } });
  const r = runBuild(w);
  assert.equal(r.status, 2);
  const err = lastJson(r.stderr);
  assert.equal(err.error, 'WEFT_THEME_TREE_W6_COLLAPSE');
  assert.ok(err.detail.includes('synthetic'));
  assert.equal(fs.existsSync(w.out), false);
});

test('the linkage choice follows the single-document rule with both candidates recorded', () => {
  const w = makeWorld('rule');
  assert.equal(runBuild(w).status, 0);
  const tree = JSON.parse(fs.readFileSync(w.out, 'utf8'));
  const shape = (name) => tree.linkage.candidates[name].levels.map((l) => [l.clusterCount, l.singleDocClusters]);
  assert.deepEqual(shape('complete'), shape('average'), 'candidates tie here');
  assert.equal(tree.linkage.chosen, 'complete');
  assert.deepEqual(Object.keys(tree.linkage.candidates).sort(), ['average', 'complete']);
});

test('two runs against the same inputs are byte-identical', () => {
  const w = makeWorld('determinism');
  assert.equal(runBuild(w).status, 0);
  const a = fs.readFileSync(w.out);
  fs.renameSync(w.out, w.out + '.one');
  assert.equal(runBuild(w).status, 0);
  assert.deepEqual(fs.readFileSync(w.out + '.one'), fs.readFileSync(w.out));
});

test('a pair row citing a corpus-absent docId fails closed and writes nothing', () => {
  const w = makeWorld('missing', { missingDoc: true });
  const r = runBuild(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_THEME_TREE_DOC_UNAVAILABLE');
  assert.equal(fs.existsSync(w.out), false);
});
