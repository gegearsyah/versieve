import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'compile-weft-graphaware-pairs.py');
const TRAINER = path.join(ROOT, 'scripts', 'train-weft-specialist.py');
const PYTHON = process.env.PYTHON || 'python';

// Synthetic world: 7 docKeys over 6 docIds (doc-b carries two chunk texts so the
// same-docId exclusion has a live case), 3 finest clusters under 2 parents.
// Sibling cosines straddle the 0.75 parent floor: the 0.8 pair must be dropped,
// the 0.6 pair kept and labeled negative.
const chunks = [
  ['doc-a', 'alpha payload a', 'k0'],
  ['doc-a2', 'alpha payload two a2', 'k0x'],
  ['doc-b', 'bravo payload b', 'k1'],
  ['doc-b', 'bravo chunk two b2', 'k1c'],
  ['doc-c', 'charlie payload c', 'k2'],
  ['doc-d', 'delta payload d', 'k3'],
  ['doc-e', 'echo payload e', 'k4'],
];
const KEYS = {};
for (const [id, text, k] of chunks) KEYS[k] = [id, text];
const docKey = (k) => `${KEYS[k][0]}#${crypto.createHash('sha256').update(KEYS[k][1]).digest('hex').slice(0, 12)}`;
const IDENT = { 'doc-a': ['m'], 'doc-a2': ['m2', 's'], 'doc-b': ['p', 's'], 'doc-c': ['p'], 'doc-d': ['p'], 'doc-e': [] };
const THEME = { 'doc-a': 'theme-a', 'doc-a2': 'theme-a', 'doc-b': 'theme-b', 'doc-c': 'theme-c', 'doc-d': 'theme-d', 'doc-e': 'theme-e' };
const VEC = {
  k0: [1, 0, 0],
  k0x: [0, 1, 0],
  k1: [0.8, 0.6, 0],
  k1c: [0.4, 0.8, Math.sqrt(0.2)],
  k2: [0.55, 0.45, Math.sqrt(1 - 0.55 * 0.55 - 0.45 * 0.45)],
  k3: [0, 0, 1],
  k4: [Math.SQRT1_2, 0, Math.SQRT1_2],
};
const LABEL_CIRCULARITY =
  "Arm A's training labels are tree-derived, and the tree is derived from the corpus the eval also draws from. " +
  'Training-pair labels are only ever a means; the verdict is read entirely off the shared ground-truth eval and ' +
  'heldout sets, which the tree never sees.';
const LABEL_CIRCULARITY_PARENT =
  "Arm A's training labels are tree-derived: under the parent label rule the labels come from the parent rung " +
  'of the theme tree, and the tree is built by the frozen encoder. Training-pair labels are only ever a means; ' +
  'the verdict is read entirely off the shared ground-truth eval and heldout sets, which the tree never sees.';

function pair(id, a, b, label, overlap, pairType = 'synthetic-pair') {
  return {
    id, policy: 'weft-pairs-v1', pairType, label,
    textA: KEYS[a][1], textB: KEYS[b][1],
    provenance: { docIds: [KEYS[a][0], KEYS[b][0]], identityOverlap: overlap, identityDisjoint: overlap === 0 },
  };
}

function buildWorld(dir) {
  fs.writeFileSync(path.join(dir, 'tree.json'), JSON.stringify({
    kind: 'weft-theme-tree-v5', profile: 'regional-logistics', seed: 7,
    docUniverse: { docKeys: Object.keys(KEYS).map(docKey) },
    knownThemes: 4, linkage: { chosen: 'complete' }, w6Guard: { collapsed: false },
    levels: [
      { threshold: 0.9, distanceThreshold: 0.1, clusterCount: 2, singleDocClusters: 0, sizeMin: 3, sizeMedian: 3.5, sizeMax: 5,
        assignments: [['k0', 'k0x', 'k1', 'k1c', 'k2'].map(docKey), ['k3', 'k4'].map(docKey)] },
      { threshold: 0.95, distanceThreshold: 0.05, clusterCount: 3, singleDocClusters: 0, sizeMin: 2, sizeMedian: 2, sizeMax: 3,
        assignments: [['k0', 'k0x'].map(docKey), ['k1', 'k1c', 'k2'].map(docKey), ['k3', 'k4'].map(docKey)] },
    ],
    operativeLevels: { finest: 1, parent: 0, parentMergeThreshold: 0.75 },
  }, null, 2) + '\n');
  const embPath = path.join(dir, 'emb.npz');
  fs.writeFileSync(path.join(dir, 'vec-spec.json'), JSON.stringify({ docKeys: Object.keys(KEYS).map(docKey), vectors: Object.keys(KEYS).map((k) => VEC[k]) }));
  fs.writeFileSync(path.join(dir, 'write-npz.py'),
    "import json, sys\nimport numpy as np\nspec = json.load(open(sys.argv[1]))\n" +
    "np.savez(sys.argv[2], docKeys=np.asarray(spec['docKeys'], dtype=np.str_), matrix=np.asarray(spec['vectors'], dtype=np.float32))\n");
  const npz = spawnSync(PYTHON, [path.join(dir, 'write-npz.py'), path.join(dir, 'vec-spec.json'), embPath], { encoding: 'utf8' });
  assert.equal(npz.status, 0, npz.stderr);
  fs.writeFileSync(path.join(dir, 'corpus.json'), JSON.stringify({
    docs: Object.keys(THEME).map((id) => ({
      id, theme: THEME[id],
      text: (Object.values(KEYS).find((v) => v[0] === id) || ['', ''])[1],
      identities: (IDENT[id] || []).map((key) => ({ key, surface: 'surface ' + key, class: 'person' })),
    })),
  }));
  const stitchedDir = path.join(dir, 'stitched-regional-logistics');
  fs.mkdirSync(stitchedDir);
  const profileRows = [
    pair('p1', 'k0', 'k0x', 'positive', 0),
    pair('p2', 'k1', 'k2', 'positive', 1),
    pair('p3', 'k3', 'k4', 'positive', 0),
    pair('p4', 'k2', 'k1c', 'positive', 1),
    pair('n1', 'k0', 'k1', 'negative', 0),
    pair('n2', 'k0x', 'k3', 'negative', 1),
    pair('n3', 'k2', 'k3', 'negative', 1),
    pair('n4', 'k4', 'k0', 'negative', 0),
  ];
  fs.writeFileSync(path.join(stitchedDir, 'train.jsonl'), profileRows.map((r) => JSON.stringify(r)).join('\n') + '\n');
  // Merged reference: the profile rows plus two rows read as rate input only.
  const m1 = pair('m1', 'k0', 'k0x', 'positive', 0, 'identity-masked-positive');
  const merged = [...profileRows, m1, pair('m2', 'k0', 'k1', 'negative', 0)];
  const mergedPath = path.join(dir, 'merged-train.jsonl');
  fs.writeFileSync(mergedPath, merged.map((r) => JSON.stringify(r)).join('\n') + '\n');
  return { treePath: path.join(dir, 'tree.json'), embPath, corpusPath: path.join(dir, 'corpus.json'),
    stitchedPath: path.join(stitchedDir, 'train.jsonl'), mergedPath, outDir: path.join(dir, 'out'), dir };
}

function run(world, extra = []) {
  return spawnSync(PYTHON, [SCRIPT, '--profile', 'regional-logistics', '--tree', world.treePath,
    '--embeddings', world.embPath, '--corpus', world.corpusPath, '--stitched', world.stitchedPath,
    '--stitched-merged', world.mergedPath, '--out-dir', world.outDir, ...extra], { encoding: 'utf8', cwd: ROOT });
}

const readRows = (file) => fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const textsOf = (r) => [r.textA, r.textB].sort().join('|');

test('graph-aware compilation: targets, identity mix, sibling floor, exclusion, receipt, determinism', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-graphaware-'));
  try {
    assert.ok(fs.existsSync(SCRIPT), 'the compiler script must exist');
    const world = buildWorld(dir);
    const result = run(world);
    assert.equal(result.status, 0, result.stderr);
    const summary = JSON.parse(result.stdout.trim());
    assert.equal(summary.profile, 'regional-logistics');
    assert.equal(summary.pairs, 8);
    assert.equal(summary.positives, 4);
    assert.equal(summary.droppedFloor, 2);

    const rows = readRows(path.join(world.outDir, 'train.jsonl'));
    assert.equal(rows.length, 8);
    const pos = rows.filter((r) => r.label === 'positive');
    const neg = rows.filter((r) => r.label === 'negative');
    const receipt = JSON.parse(fs.readFileSync(path.join(world.outDir, 'receipt.json'), 'utf8'));
    // 1: totals and positive rate match the stitched-derived targets.
    assert.equal(receipt.targets.total, 8);
    assert.equal(receipt.targets.positives, 4);
    assert.equal(receipt.targets.negatives, 4);
    assert.equal(receipt.targets.positiveRate, 0.5);
    assert.equal(receipt.achieved.total, 8);
    assert.equal(receipt.achieved.positives, 4);
    assert.equal(receipt.achieved.positiveRate, 0.5);
    assert.equal(new Set(rows.map((r) => r.id)).size, 8, 'row ids are unique');
    // 2: identity-overlap mirroring matches the stitched shares.
    assert.equal(pos.filter((r) => r.provenance.identityOverlap > 0).length, 2);
    assert.equal(neg.filter((r) => r.provenance.identityOverlap > 0).length, 2);
    assert.equal(receipt.achieved.identityOverlapSharePositive, 0.5);
    assert.equal(receipt.achieved.identityOverlapShareNegative, 0.5);
    // 3: the above-floor 0.8 sibling pair is dropped, the 0.6 one kept.
    const kept = rows.find((r) => textsOf(r) === textsOf({ textA: KEYS.k0x[1], textB: KEYS.k1[1] }));
    assert.ok(!rows.some((r) => textsOf(r) === textsOf({ textA: KEYS.k0[1], textB: KEYS.k1[1] })), '0.8 sibling pair absent');
    assert.ok(kept, 'the 0.6 sibling pair stays');
    assert.equal(kept.pairType, 'graphaware-sibling-negative');
    assert.equal(kept.label, 'negative');
    assert.equal(receipt.negatives.droppedFloorCandidates, 2);
    assert.equal(receipt.negatives.hardPoolAvailable, 4);
    // 4: same-docId pairs never appear and are counted.
    assert.ok(!rows.some((r) => textsOf(r) === textsOf({ textA: KEYS.k1[1], textB: KEYS.k1c[1] })), 'same-docId co-cluster pair absent');
    assert.equal(receipt.positives.excludedSameDoc, 1);
    assert.ok(receipt.positives.spannedPct >= 0.8, 'positives span the finest clusters');
    // 5: the trainer loader consumes the output as-is.
    const compat = spawnSync(PYTHON, ['-c',
      'import importlib.util,sys;from pathlib import Path;' +
      "spec=importlib.util.spec_from_file_location('trainer',sys.argv[1]);" +
      'm=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);' +
      'print(len(m.load_pairs(Path(sys.argv[2]))))', TRAINER, path.join(world.outDir, 'train.jsonl')], { encoding: 'utf8' });
    assert.equal(compat.status, 0, compat.stderr);
    assert.equal(compat.stdout.trim(), '8');
    // 6: receipt statement is verbatim and every row carries exactly two themes.
    assert.equal(receipt.kind, 'weft-graphaware-pairs-receipt-v1');
    assert.equal(receipt.labelCircularity, LABEL_CIRCULARITY);
    for (const r of rows) {
      assert.equal(r.policy, 'weft-graphaware-pairs-v1');
      assert.ok(r.label === 'positive' || r.label === 'negative', 'labels are binary strings');
      assert.equal(r.provenance.themes.length, 2);
      assert.equal(typeof r.provenance.docDocCosine, 'number');
      assert.ok(fs.existsSync(path.join(world.outDir, 'train.jsonl.gz')), 'the gz artifact exists');
      assert.equal(r.provenance.sources.join(','), 'synthetic-estate,synthetic-estate');
    }
    const counts = {};
    for (const r of rows) counts[r.pairType] = (counts[r.pairType] || 0) + 1;
    assert.equal(counts['graphaware-cocluster-positive'], 4);
    assert.equal(counts['graphaware-sibling-negative'], 2);
    assert.equal(counts['graphaware-cross-cluster-negative'], 2);
    // 7: two runs give byte-identical artifacts.
    const again = run(world, ['--out-dir', world.outDir + '2']);
    assert.equal(again.status, 0, again.stderr);
    const one = path.join(world.outDir, 'train.jsonl');
    const two = path.join(world.outDir + '2', 'train.jsonl');
    assert.deepEqual(fs.readFileSync(two), fs.readFileSync(one), 'train.jsonl bytes are reproducible');
    assert.deepEqual(fs.readFileSync(two + '.gz'), fs.readFileSync(one + '.gz'), 'train.jsonl.gz bytes are reproducible');
    // Plan mode: full pipeline accounting, nothing written.
    const plan = run(world, ['--mode', 'plan', '--out-dir', path.join(world.dir, 'plan-out')]);
    assert.equal(plan.status, 0, plan.stderr);
    assert.equal(JSON.parse(plan.stdout).mode, 'plan');
    assert.ok(!fs.existsSync(path.join(world.dir, 'plan-out')), 'plan mode writes nothing');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('parent label rule: positives from the parent rung, negatives split at the 0.55 cut, no sibling type', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-graphaware-parent-'));
  try {
    const world = buildWorld(dir);
    const out = world.outDir + '-parent';
    const result = run(world, ['--label-rule', 'parent', '--out-dir', out]);
    assert.equal(result.status, 0, result.stderr);
    const rows = readRows(path.join(out, 'train.jsonl'));
    assert.equal(rows.length, 8);
    const pos = rows.filter((r) => r.label === 'positive');
    const hard = rows.filter((r) => r.pairType === 'graphaware-near-topic-negative');
    const easy = rows.filter((r) => r.pairType === 'graphaware-cross-cluster-negative');
    // (a) the sibling pool is a finest-rule mechanism and must not survive the parent rule
    assert.ok(!rows.some((r) => r.pairType === 'graphaware-sibling-negative'), 'no sibling pairs under the parent rule');
    assert.equal(hard.length, 2);
    assert.equal(easy.length, 2);
    // (b) positives share a parent cluster and never a docId, at the parent rung
    for (const r of pos) {
      assert.equal(r.pairType, 'graphaware-cocluster-positive');
      assert.notEqual(r.provenance.parentCluster, null);
      assert.notEqual(r.provenance.docIds[0], r.provenance.docIds[1]);
    }
    // (c) negatives are cross-parent, split at the 0.55 docDocCosine cut
    for (const r of hard) {
      assert.equal(r.provenance.parentCluster, null);
      assert.ok(r.provenance.docDocCosine >= 0.55, `hard negative rides the tail: ${r.provenance.docDocCosine}`);
    }
    for (const r of easy) {
      assert.equal(r.provenance.parentCluster, null);
      assert.ok(r.provenance.docDocCosine < 0.55, `easy negative stays in the body: ${r.provenance.docDocCosine}`);
    }
    // (d) the receipt records the rule, the cut, per-pool counts, cosine stats, no floor drops
    const receipt = JSON.parse(fs.readFileSync(path.join(out, 'receipt.json'), 'utf8'));
    assert.equal(receipt.labelRule, 'parent');
    assert.equal(receipt.negatives.hardPoolCosineThreshold, 0.55);
    assert.equal(receipt.negatives.hardAchieved, 2);
    assert.equal(receipt.negatives.easyAchieved, 2);
    assert.equal(receipt.negatives.easyFillFromHardShortfall, 0);
    assert.equal(receipt.negatives.droppedFloorCandidates, null);
    assert.equal(receipt.negatives.hardPoolAvailable, null);
    assert.equal(typeof receipt.negatives.hardCosineStats.mean, 'number');
    assert.equal(typeof receipt.negatives.hardCosineStats.p10, 'number');
    assert.equal(typeof receipt.negatives.hardCosineStats.median, 'number');
    assert.equal(typeof receipt.negatives.hardCosineStats.p90, 'number');
    assert.equal(typeof receipt.negatives.easyCosineStats.median, 'number');
    assert.equal(typeof receipt.positives.pairCosineStats.p90, 'number');
    assert.equal(receipt.labelCircularity, LABEL_CIRCULARITY_PARENT);
    assert.equal(receipt.positives.excludedSameDoc, 1);
    for (const r of rows) assert.equal(r.provenance.themes.length, 2);
    assert.ok(fs.existsSync(path.join(out, 'train.jsonl.gz')), 'the gz artifact exists');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('graph-aware compilation fails closed when a tree docKey cannot be reconstructed', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-graphaware-miss-'));
  try {
    const world = buildWorld(dir);
    // Drop every stitched row carrying doc-e text, so doc-e's docKey is unrecoverable.
    const remaining = fs.readFileSync(world.stitchedPath, 'utf8').split('\n').filter(Boolean)
      .filter((l) => !l.includes('echo payload e'));
    fs.writeFileSync(world.stitchedPath, remaining.join('\n') + '\n');
    const result = run(world);
    assert.equal(result.status, 2, `typed failure must exit 2, got ${result.status}`);
    const err = JSON.parse(result.stderr.trim().split('\n').filter(Boolean).pop());
    assert.ok(String(err.error).startsWith('WEFT_GRAPHAWARE_'), 'the failure is a typed error');
    assert.ok(!fs.existsSync(world.outDir), 'nothing is written on a typed failure');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
