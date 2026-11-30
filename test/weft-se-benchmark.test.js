import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the Stack Exchange three-arm benchmark runner (issue #83).
// score-only and plan are pure-CPU paths; train/eval only run on a GPU and are
// exercised here up to their fail-closed guards. Expected F1 values are worked
// by hand from the fixture.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'run-weft-se-benchmark.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());
const close = (actual, expected, eps = 1e-6) =>
  assert.ok(Math.abs(actual - expected) <= eps, `${actual} != ${expected}`);

function world(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-bench-' + name + '-'));
  return { dir, out: path.join(dir, 'out') };
}

function writeJsonl(file, rows) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, rows.map((row) => JSON.stringify(row) + '\n').join(''));
}

// eval-questions rows only need id + theme for score-only; the rest is the
// extractor contract and is carried through untouched.
function writeEvalQuestions(dir, rows) {
  const file = path.join(dir, 'eval-questions.jsonl');
  writeJsonl(file, rows.map((row) => ({
    id: row.id, question: row.question || 'q ' + row.id, expectedAnswer: '',
    theme: row.theme, threadKey: row.id,
  })));
  return file;
}

function writePredictions(out, rows) {
  const file = path.join(out, 'predictions.jsonl');
  writeJsonl(file, rows.map((row) => ({
    id: row.id, question: row.question || 'q ' + row.id,
    expectedAnswer: row.expectedAnswer, prediction: row.prediction,
  })));
}

const scoreOnly = (w, evalQuestions) => run([
  '--mode', 'score-only', '--model', 'qwen15', '--arm', 'weft',
  '--eval-questions', evalQuestions, '--out', w.out,
]);
const readReceipt = (w) => JSON.parse(fs.readFileSync(path.join(w.out, 'benchmark-receipt.json'), 'utf8'));

// --- Cycle 1: normalization, exact match, perfect answers ------------------

test('case and punctuation normalize away, and a perfect answer scores 1.0', () => {
  const w = world('perfect');
  const questions = writeEvalQuestions(w.dir, [
    { id: 'q1', theme: 'alpha' },
    { id: 'q2', theme: 'alpha' },
    { id: 'q3', theme: 'alpha' },
  ]);
  writePredictions(w.out, [
    { id: 'q1', expectedAnswer: 'the quick brown fox', prediction: 'The Quick Brown Fox!' },
    { id: 'q2', expectedAnswer: 'Hello World', prediction: 'hello, world' },
    { id: 'q3', expectedAnswer: 'dont stop', prediction: "Don't stop" },
  ]);
  const r = scoreOnly(w, questions);
  assert.equal(r.status, 0, r.stderr);
  const receipt = readReceipt(w);
  assert.equal(receipt.questionCount, 3);
  assert.equal(receipt.meanTokenF1, 1.0);
  assert.equal(receipt.exactMatchRate, 1.0);
  assert.equal(receipt.perTheme.alpha, 1.0);
});

// --- Cycle 2: partial overlap, empty prediction, both empty ---------------

test('partial overlap, empty prediction and both-empty follow the F1 definition', () => {
  const w = world('partial');
  const questions = writeEvalQuestions(w.dir, [
    { id: 'q1', theme: 'alpha' },
    { id: 'q2', theme: 'alpha' },
    { id: 'q3', theme: 'beta' },
  ]);
  writePredictions(w.out, [
    // p=[the,quick,red,fox] r=[the,quick,brown,fox], overlap 3 -> 0.75
    { id: 'q1', expectedAnswer: 'the quick brown fox', prediction: 'the quick red fox' },
    // one side empty -> 0.0
    { id: 'q2', expectedAnswer: 'hello world', prediction: '' },
    // both empty -> 1.0 and an exact match
    { id: 'q3', expectedAnswer: '', prediction: '' },
  ]);
  const r = scoreOnly(w, questions);
  assert.equal(r.status, 0, r.stderr);
  const receipt = readReceipt(w);
  close(receipt.meanTokenF1, (0.75 + 0.0 + 1.0) / 3);
  close(receipt.exactMatchRate, 1 / 3);
  close(receipt.perTheme.alpha, (0.75 + 0.0) / 2);
  assert.equal(receipt.perTheme.beta, 1.0);
});

// --- Cycle 3: per-theme aggregation --------------------------------------

test('per-theme F1 aggregates question means by theme', () => {
  const w = world('theme');
  const questions = writeEvalQuestions(w.dir, [
    { id: 'q1', theme: 'alpha' },
    { id: 'q2', theme: 'alpha' },
    { id: 'q3', theme: 'beta' },
  ]);
  writePredictions(w.out, [
    { id: 'q1', expectedAnswer: 'same', prediction: 'same' }, // 1.0
    // p=[alpha] r=[alpha,beta,gamma], overlap 1 -> P=1 R=1/3 -> F1=0.5
    { id: 'q2', expectedAnswer: 'alpha beta gamma', prediction: 'alpha' },
    { id: 'q3', expectedAnswer: 'alpha beta gamma', prediction: 'zzz' }, // 0.0
  ]);
  const r = scoreOnly(w, questions);
  assert.equal(r.status, 0, r.stderr);
  const receipt = readReceipt(w);
  assert.equal(receipt.questionCount, 3);
  assert.equal(receipt.perTheme.alpha, 0.75);
  assert.equal(receipt.perTheme.beta, 0.0);
  assert.equal(receipt.meanTokenF1, 0.5);
  close(receipt.exactMatchRate, 1 / 3);
});

// --- Cycle 4: score-only fail-closed -------------------------------------

test('a missing predictions file fails closed and writes no receipt', () => {
  const w = world('nopred');
  const questions = writeEvalQuestions(w.dir, [{ id: 'q1', theme: 'alpha' }]);
  const r = scoreOnly(w, questions);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_PREDICTIONS_MISSING');
  assert.equal(fs.existsSync(path.join(w.out, 'benchmark-receipt.json')), false);
});

// --- Cycle 5: plan mode resolves the model and discloses args -------------

test('plan mode prints the resolved local model path and arg disclosure', () => {
  const w = world('plan');
  const docs = path.join(w.dir, 'weft-documents.jsonl');
  fs.writeFileSync(docs, '{"id":"weft-000000","text":"hello"}\n');
  const questions = writeEvalQuestions(w.dir, [{ id: 'q1', theme: 'alpha' }]);
  const r = run([
    '--mode', 'plan', '--model', 'lfm3', '--arm', 'weft',
    '--docs', docs, '--eval-questions', questions,
    '--adapter-dir', path.join(w.dir, 'adapter'), '--out', w.out,
  ]);
  assert.equal(r.status, 0, r.stderr);
  const plan = lastJson(r.stdout);
  assert.equal(plan.kind, 'weft-se-benchmark-plan');
  assert.equal(plan.mode, 'plan');
  assert.equal(plan.model.resolvedPath, 'D:/open-model/LFM3-1.7B-Base');
  assert.equal(plan.model.trustRemoteCode, true);
  assert.equal(plan.args.seed, 20261130);
  assert.equal(plan.lora.r, 16);
  assert.equal(plan.lora.loraAlpha, 32);
  assert.equal(plan.offlineEnv.HF_HUB_OFFLINE, '1');
  assert.equal(plan.offlineEnv.TRANSFORMERS_OFFLINE, '1');
});

test('plan mode resolves the Qwen snapshot from the HF cache', () => {
  const w = world('plan-qwen');
  const r = run(['--mode', 'plan', '--model', 'qwen15', '--arm', 'random', '--out', w.out]);
  assert.equal(r.status, 0, r.stderr);
  const plan = lastJson(r.stdout);
  assert.ok(plan.model.resolvedPath.includes('Qwen2.5-1.5B-Instruct'),
    plan.model.resolvedPath);
  assert.equal(plan.model.trustRemoteCode, false);
});

// --- Cycle 6: fail-closed guards reachable without torch ------------------

test('an unknown model key fails closed', () => {
  const w = world('unknown-model');
  const r = run(['--mode', 'plan', '--model', 'nope', '--arm', 'weft', '--out', w.out]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_UNKNOWN_MODEL');
});

test('an unknown arm fails closed', () => {
  const w = world('unknown-arm');
  const r = run(['--mode', 'plan', '--model', 'lfm3', '--arm', 'nope', '--out', w.out]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_UNKNOWN_ARM');
});

test('a missing docs file fails closed before any GPU work', () => {
  const w = world('nodocs');
  const r = run([
    '--mode', 'train', '--model', 'lfm3', '--arm', 'weft',
    '--docs', path.join(w.dir, 'absent.jsonl'),
    '--adapter-dir', path.join(w.dir, 'adapter'), '--out', w.out,
  ]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_DOCS_MISSING');
  assert.equal(fs.existsSync(path.join(w.out, 'finetune-receipt.json')), false);
});

test('a missing eval-questions file fails closed before any GPU work', () => {
  const w = world('noquestions');
  const adapter = path.join(w.dir, 'adapter');
  fs.mkdirSync(adapter, { recursive: true });
  fs.writeFileSync(path.join(adapter, 'adapter_config.json'), '{}\n');
  const r = run([
    '--mode', 'eval', '--model', 'lfm3', '--arm', 'weft',
    '--eval-questions', path.join(w.dir, 'absent.jsonl'),
    '--adapter-dir', adapter, '--out', w.out,
  ]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_EVAL_QUESTIONS_MISSING');
  assert.equal(fs.existsSync(path.join(w.out, 'predictions.jsonl')), false);
});

test('empty training docs fail closed before any GPU work', () => {
  const w = world('emptydocs');
  const docs = path.join(w.dir, 'empty.jsonl');
  fs.writeFileSync(docs, '');
  const r = run([
    '--mode', 'train', '--model', 'lfm3', '--arm', 'weft',
    '--docs', docs, '--adapter-dir', path.join(w.dir, 'adapter'), '--out', w.out,
  ]);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_BENCH_DOCS_EMPTY');
  assert.equal(fs.existsSync(path.join(w.out, 'finetune-receipt.json')), false);
});
