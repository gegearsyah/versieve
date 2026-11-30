import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the Stack Exchange eval-question extractor (issue #83).
// Runs the Python CLI against a synthetic dump + corpus in the OS temp dir, so
// the committed corpus and any GPU are never touched. Expected questions and
// answers are worked by hand from the fixture.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'extract-weft-se-eval-questions.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());
const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

const xmlEscape = (s) => String(s)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// Posts.xml rows: question posts carry Title/Body, answer posts carry ParentId.
function postsXml(rows) {
  const lines = rows.map((row) => '  <row ' + Object.entries(row)
    .map(([k, v]) => `${k}="${xmlEscape(v)}"`).join(' ') + ' />');
  return '<?xml version="1.0" encoding="utf-8"?>\n<posts>\n' + lines.join('\n') + '\n</posts>\n';
}

// A dump dir holding Posts.xml plus a corpus dir with the four contract files.
// spec.questions: [{ id, title, body, theme }]
// spec.answers:   [{ id, parent, body, score, date }]
// spec.identityDisjoint defaults to true.
function extractorWorld(name, spec) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-evalq-' + name + '-'));
  const dumpDir = path.join(root, 'dump');
  const corpusDir = path.join(root, 'corpus');
  fs.mkdirSync(dumpDir, { recursive: true });
  fs.mkdirSync(corpusDir, { recursive: true });

  const rows = [];
  for (const q of spec.questions) {
    rows.push({
      Id: q.id, PostTypeId: 1, Title: q.title, Body: q.body,
      Tags: q.tags || ('<' + q.theme + '>'), Score: q.score === undefined ? 1 : q.score,
      CreationDate: q.date || '2020-01-01T00:00:00',
    });
  }
  for (const a of spec.answers) {
    rows.push({
      Id: a.id, PostTypeId: 2, ParentId: a.parent, Body: a.body,
      Score: a.score === undefined ? 0 : a.score,
      CreationDate: a.date || '2020-01-01T00:00:00',
    });
  }
  fs.writeFileSync(path.join(dumpDir, 'Posts.xml'), postsXml(rows));

  const threads = {};
  const evalThreadKeys = [];
  for (const q of spec.questions) {
    const threadKey = 'post-' + q.id;
    threads[threadKey] = {
      theme: q.theme, questionKey: threadKey, unitKeys: [threadKey],
      answerCount: 0, eval: true,
    };
    evalThreadKeys.push(threadKey);
  }
  const write = (file, value) => fs.writeFileSync(
    path.join(corpusDir, file), JSON.stringify(value, null, 2) + '\n');
  write('units.json', {});
  write('threads.json', threads);
  write('splits.json', {
    evalThreadKeys: evalThreadKeys.slice().sort(),
    trainThreadKeys: [], exemptUserIds: [], achievedEvalUnitShare: 0.5,
  });
  write('receipt.json', {
    kind: 'weft-se-corpus-v1', seed: 20261130, counts: {},
    gates: { identityDisjoint: spec.identityDisjoint !== false },
  });
  return { root, dumpDir, corpusDir, out: path.join(root, 'out') };
}

const runWorld = (w, extra = []) => run([
  '--dump-dir', w.dumpDir, '--corpus-dir', w.corpusDir, '--out', w.out, ...extra]);
const readJson = (w, name) => JSON.parse(fs.readFileSync(path.join(w.out, name), 'utf8'));
const readJsonl = (w, name) => fs.readFileSync(path.join(w.out, name), 'utf8')
  .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));

// --- Cycle 1: question composition and best-answer selection --------------

function selectionWorld() {
  return extractorWorld('select', {
    questions: [
      { id: '100', title: 'How to configure X?', body: '<p>Question body one</p>', theme: 'alpha' },
      { id: '200', title: 'Tie question', body: '<p>Body two</p>', theme: 'beta' },
      { id: '300', title: 'No answer here', body: '<p>Body three</p>', theme: 'gamma' },
    ],
    answers: [
      // Score dominates the date: 105 wins despite the later creation date.
      { id: '105', parent: '100', body: '<p>Highest score answer</p>', score: 9, date: '2021-05-05T00:00:00' },
      { id: '101', parent: '100', body: '<p>Low score answer</p>', score: 3, date: '2020-01-01T00:00:00' },
      // All tie at score 5: 202 is earliest; 203 shares the date but has a larger id.
      { id: '201', parent: '200', body: '<p>Answer 201</p>', score: 5, date: '2020-06-02T00:00:00' },
      { id: '202', parent: '200', body: '<p>Answer 202</p>', score: 5, date: '2020-06-01T00:00:00' },
      { id: '203', parent: '200', body: '<p>Answer 203</p>', score: 5, date: '2020-06-01T00:00:00' },
    ],
  });
}

test('the question is title plus blank line plus body, from the best answer by score then date then id', () => {
  const w = selectionWorld();
  const r = runWorld(w);
  assert.equal(r.status, 0, r.stderr);
  const rows = readJsonl(w, 'eval-questions.jsonl');
  assert.equal(rows.length, 2);
  // Deterministic order by threadKey.
  assert.deepEqual(rows.map((row) => row.threadKey), ['post-100', 'post-200']);

  assert.deepEqual(rows[0], {
    id: 'post-100',
    question: 'How to configure X?\n\nQuestion body one',
    expectedAnswer: 'Highest score answer',
    theme: 'alpha',
    threadKey: 'post-100',
  });
  assert.deepEqual(rows[1], {
    id: 'post-200',
    question: 'Tie question\n\nBody two',
    expectedAnswer: 'Answer 202',
    theme: 'beta',
    threadKey: 'post-200',
  });

  const receipt = readJson(w, 'receipt.json');
  assert.equal(receipt.questionCount, 2);
  assert.equal(receipt.skippedNoAnswer, 1);
  assert.deepEqual(receipt.perTheme, { alpha: 1, beta: 1 });
});

// --- Cycle 2: no-answer threads are skipped and counted -------------------

test('an eval thread with no answer is skipped and counted in the receipt', () => {
  const w = selectionWorld();
  assert.equal(runWorld(w).status, 0);
  const receipt = readJson(w, 'receipt.json');
  assert.equal(receipt.skippedNoAnswer, 1);
  assert.ok(!readJsonl(w, 'eval-questions.jsonl').some((row) => row.threadKey === 'post-300'));
  // The no-answer thread's theme never contributes a question count.
  assert.equal(receipt.perTheme.gamma, undefined);
});

// --- Cycle 3: byte-identical determinism ---------------------------------

test('two runs are byte-identical', () => {
  const w = selectionWorld();
  assert.equal(runWorld(w).status, 0);
  const first = {};
  for (const name of ['eval-questions.jsonl', 'receipt.json']) {
    first[name] = fs.readFileSync(path.join(w.out, name));
  }
  assert.equal(runWorld(w).status, 0);
  for (const name of Object.keys(first)) {
    assert.deepEqual(fs.readFileSync(path.join(w.out, name)), first[name], name);
  }
});

// --- Cycle 4: receipt schema, hashes, no question or answer text ---------

test('the receipt records hashes and counts but no question or answer text', () => {
  const w = extractorWorld('receipt', {
    questions: [
      { id: '1', title: 'SECRET-QUESTION-TITLE', body: '<p>SECRET-QUESTION-BODY</p>', theme: 'alpha' },
    ],
    answers: [
      { id: '2', parent: '1', body: '<p>SECRET-ANSWER-BODY</p>', score: 4 },
    ],
  });
  const r = runWorld(w);
  assert.equal(r.status, 0, r.stderr);
  const raw = fs.readFileSync(path.join(w.out, 'receipt.json'), 'utf8');
  for (const marker of ['SECRET-QUESTION-TITLE', 'SECRET-QUESTION-BODY', 'SECRET-ANSWER-BODY']) {
    assert.ok(!raw.includes(marker), 'the receipt must not carry ' + marker);
  }
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  const receipt = JSON.parse(raw);
  assert.equal(receipt.kind, 'weft-se-eval-questions-v1');
  assert.equal(receipt.dumpPostsSha256, sha256(path.join(w.dumpDir, 'Posts.xml')));
  assert.equal(receipt.corpusReceiptSha256, sha256(path.join(w.corpusDir, 'receipt.json')));
  assert.equal(receipt.questionCount, 1);
  assert.equal(receipt.skippedNoAnswer, 0);
  assert.deepEqual(receipt.perTheme, { alpha: 1 });
});

// --- Cycle 5: fail-closed guards -----------------------------------------

test('a missing dump fails closed and writes nothing', () => {
  const w = selectionWorld();
  fs.rmSync(w.dumpDir, { recursive: true, force: true });
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_EVALQ_DUMP_NOT_FOUND');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
  assert.equal(fs.existsSync(path.join(w.out, 'eval-questions.jsonl')), false);
});

test('a corpus whose identityDisjoint gate is false fails closed', () => {
  const w = extractorWorld('identity', {
    identityDisjoint: false,
    questions: [{ id: '1', title: 'Q', body: '<p>B</p>', theme: 'alpha' }],
    answers: [{ id: '2', parent: '1', body: '<p>A</p>', score: 1 }],
  });
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_EVALQ_IDENTITY_DISJOINT_FALSE');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
});

test('an eval split with zero answerable questions fails closed', () => {
  const w = extractorWorld('zero', {
    questions: [{ id: '1', title: 'No answers', body: '<p>B</p>', theme: 'alpha' }],
    answers: [],
  });
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_EVALQ_NO_QUESTIONS');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
});

test('a missing corpus file fails closed', () => {
  const w = selectionWorld();
  fs.rmSync(path.join(w.corpusDir, 'splits.json'));
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_EVALQ_CORPUS_NOT_FOUND');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
});
