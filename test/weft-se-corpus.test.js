import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Contract test for the Stack Exchange corpus builder (issue #83, Lane 2):
// runs as a child process against synthetic dump worlds in the OS temp dir, so
// no real dump and no network are touched. Expected values are worked by hand.
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCRIPT = path.join(ROOT, 'scripts', 'build-weft-se-corpus.py');
const PYTHON = process.env.PYTHON || 'python';

const run = (args) => spawnSync(PYTHON, [SCRIPT, ...args], { cwd: ROOT, encoding: 'utf8' });
const lastJson = (text) => JSON.parse(String(text).trim().split(/\r?\n/).filter(Boolean).pop());

// XML-escape one attribute value so a raw HTML body survives XML decoding and
// reaches the module exactly as the test wrote it.
const esc = (value) => String(value)
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;');
const row = (attrs) => '<row ' + Object.entries(attrs)
  .map(([key, value]) => key + '="' + esc(value) + '"').join(' ') + ' />';
const doc = (tag, rows) => '<?xml version="1.0" encoding="utf-8"?>\n<' + tag + '>\n'
  + rows.map(row).join('\n') + '\n</' + tag + '>\n';

function world(name, spec) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'weft-se-' + name + '-'));
  const dump = spec.nested ? path.join(dir, 'devops.stackexchange.com') : dir;
  fs.mkdirSync(dump, { recursive: true });
  const files = {
    'Posts.xml': doc('posts', spec.posts || []),
    'Comments.xml': doc('comments', spec.comments || []),
    'Users.xml': doc('users', [{ Id: '1', DisplayName: 'someone' }]),
  };
  for (const [file, content] of Object.entries(files)) {
    if ((spec.missing || []).includes(file)) continue;
    fs.writeFileSync(path.join(dump, file), content);
  }
  return { dir, dump, out: path.join(dir, 'out') };
}

const runWorld = (w, extra = []) => run(['--dump-dir', w.dump, '--out', w.out, ...extra]);
const readOut = (w, name) => JSON.parse(fs.readFileSync(path.join(w.out, name), 'utf8'));
const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

const question = (id, tags, extra = {}) => ({
  Id: String(id), PostTypeId: '1', Tags: tags, Body: 'body ' + id,
  CreationDate: '2019-01-0' + id + 'T00:00:00.000', Score: '0', ...extra,
});
const answer = (id, parent, extra = {}) => ({
  Id: String(id), PostTypeId: '2', ParentId: String(parent), Body: 'answer ' + id,
  CreationDate: '2019-01-02T00:00:00.000', Score: '0', ...extra,
});
const comment = (id, post, text, extra = {}) => ({
  Id: String(id), PostId: String(post), Text: text,
  CreationDate: '2019-01-03T00:00:00.000', ...extra,
});

// --- Cycle 1: theme assignment -------------------------------------------

test('theme is the least frequent supported tag with a lexicographic tie-break', () => {
  const w = world('theme', {
    posts: [
      // Pipe-delimited Tags, the format the inspected dump generation uses.
      question(1, '|common|beta|'),
      // gamma appears once, below the support floor, so it never wins.
      question(2, '|common|gamma|'),
      // Angle-bracket Tags, the classic format, must parse the same way.
      question(3, '<common>'),
      question(4, '|common|beta|'),
      // Equal counts: aa beats zz lexicographically.
      question(5, '<zz><aa>'),
      question(6, '|zz|aa|'),
    ],
  });
  const r = runWorld(w, ['--min-theme-questions', '2']);
  assert.equal(r.status, 0, r.stderr);
  const units = readOut(w, 'units.json');
  assert.equal(units['post-1'].theme, 'beta');
  assert.equal(units['post-2'].theme, 'common');
  assert.equal(units['post-3'].theme, 'common');
  assert.equal(units['post-4'].theme, 'beta');
  assert.equal(units['post-5'].theme, 'aa');
  assert.equal(units['post-6'].theme, 'aa');
  const receipt = readOut(w, 'receipt.json');
  assert.deepEqual(receipt.counts.perThemeQuestions, { aa: 2, beta: 2, common: 2 });
});

// --- Cycle 2: unsupported tags drop the whole subtree ---------------------

test('a question with no supported tag drops its answers and comments', () => {
  const w = world('drop', {
    posts: [
      question(1, '|good|'),
      answer(2, 1, { OwnerUserId: '7' }),
      question(3, '|good|'),
      question(4, '|orphan|'),
      answer(5, 4),
    ],
    comments: [
      comment(10, 1, 'on question'), comment(11, 2, 'on answer'),
      comment(12, 4, 'on dropped question'), comment(13, 5, 'on dropped answer'),
    ],
  });
  const r = runWorld(w, ['--min-theme-questions', '2']);
  assert.equal(r.status, 0, r.stderr);
  const units = readOut(w, 'units.json');
  assert.deepEqual(Object.keys(units).sort(),
    ['comment-10', 'comment-11', 'post-1', 'post-2', 'post-3']);
  assert.equal(units['post-4'], undefined);
  assert.equal(units['post-5'], undefined);
  assert.equal(units['comment-12'], undefined);
  assert.equal(units['comment-13'], undefined);
  const receipt = readOut(w, 'receipt.json');
  assert.equal(receipt.droppedUnsupportedTagThreads, 1);
  assert.equal(receipt.counts.questions, 2);
  assert.equal(receipt.counts.answers, 1);
  assert.equal(receipt.counts.comments, 2);
});

// --- Cycle 3: thread and parent linkage ----------------------------------

test('answers and comments link to their parent and thread', () => {
  const w = world('linkage', {
    posts: [
      question(1, '|t|', { Score: '3' }),
      answer(2, 1, { Score: '5' }),
      answer(3, 1),
      question(10, '|t|'),
    ],
    comments: [
      comment(20, 1, 'c20', { Score: '9' }),
      comment(21, 2, 'c21'),
      comment(22, 3, 'c22'),
    ],
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const units = readOut(w, 'units.json');
  assert.equal(units['post-1'].parentKey, null);
  assert.equal(units['post-1'].thread, 'post-1');
  assert.equal(units['post-1'].type, 'question');
  assert.equal(units['post-1'].score, 3);
  assert.equal(units['post-2'].parentKey, 'post-1');
  assert.equal(units['post-2'].thread, 'post-1');
  assert.equal(units['post-2'].type, 'answer');
  assert.equal(units['post-2'].score, 5);
  assert.equal(units['post-3'].parentKey, 'post-1');
  assert.equal(units['comment-20'].parentKey, 'post-1');
  assert.equal(units['comment-20'].thread, 'post-1');
  assert.equal(units['comment-20'].type, 'comment');
  assert.equal(units['comment-20'].score, 0);
  assert.equal(units['comment-21'].parentKey, 'post-2');
  assert.equal(units['comment-21'].thread, 'post-1');
  assert.equal(units['comment-22'].parentKey, 'post-3');
  const threads = readOut(w, 'threads.json');
  assert.equal(threads['post-1'].questionKey, 'post-1');
  assert.equal(threads['post-1'].theme, 't');
  assert.equal(threads['post-1'].answerCount, 2);
  assert.deepEqual(threads['post-1'].unitKeys,
    ['comment-20', 'comment-21', 'comment-22', 'post-1', 'post-2', 'post-3']);
  assert.deepEqual(threads['post-10'].unitKeys, ['post-10']);
  assert.equal(threads['post-10'].answerCount, 0);
  const splits = readOut(w, 'splits.json');
  // Smallest first: the 1-unit thread fills eval before the 6-unit thread.
  assert.deepEqual(splits.evalThreadKeys, ['post-10']);
  assert.deepEqual(splits.trainThreadKeys, ['post-1']);
});

// --- Cycle 4: HTML stripping and entity decoding -------------------------

test('unit text is tag-stripped, entity-decoded and whitespace-normalized', () => {
  const w = world('html', {
    posts: [
      question(1, '|t|', { Body: '<p>Hello &amp; <b>world</b></p><pre>code  here</pre>' }),
      question(2, '|t|', { Body: 'plain' }),
    ],
    comments: [comment(10, 1, '<i>nice&nbsp;one</i>')],
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const units = readOut(w, 'units.json');
  assert.equal(units['post-1'].text, 'Hello & world code here');
  assert.equal(units['post-2'].text, 'plain');
  assert.equal(units['comment-10'].text, 'nice one');
  const receipt = readOut(w, 'receipt.json');
  assert.match(receipt.htmlDecodeMethod, /html\.unescape/);
});

// --- Cycle 5: identity-disjoint split ------------------------------------

test('threads sharing a user land on the same split side', () => {
  const w = world('identity', {
    posts: [
      question(1, '|t|', { OwnerUserId: '100' }),
      question(2, '|t|', { OwnerUserId: '100' }),
      question(3, '|t|', { OwnerUserId: '200' }),
    ],
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const splits = readOut(w, 'splits.json');
  // Smallest first: the 1-unit thread fills eval, then the 2-unit shared-user
  // component lands whole in train, so user 100 stays on one side.
  assert.deepEqual(splits.evalThreadKeys, ['post-3']);
  assert.deepEqual(splits.trainThreadKeys, ['post-1', 'post-2']);
  assert.ok(Math.abs(splits.achievedEvalUnitShare - 1 / 3) < 1e-9);
  const receipt = readOut(w, 'receipt.json');
  assert.equal(receipt.gates.identityDisjoint, true);
  assert.equal(receipt.counts.evalThreads, 1);
  assert.equal(receipt.counts.trainThreads, 2);
});

// --- Cycle 6: power-user exemption ---------------------------------------

test('users above the unit cap are exempted from the disjointness graph', () => {
  const w = world('power', {
    posts: [
      question(1, '|t|', { OwnerUserId: '100' }),
      question(2, '|t|', { OwnerUserId: '100' }),
      question(3, '|t|', { OwnerUserId: '200' }),
      question(4, '|t|', { OwnerUserId: '300' }),
    ],
  });
  // User 100 owns two units, so a cap of 1 exempts them and stops the two
  // threads from being glued together by the ubiquity rule.
  const r = runWorld(w, ['--min-theme-questions', '1', '--power-user-cap', '1']);
  assert.equal(r.status, 0, r.stderr);
  const splits = readOut(w, 'splits.json');
  assert.deepEqual(splits.evalThreadKeys, ['post-1']);
  assert.deepEqual(splits.trainThreadKeys, ['post-2', 'post-3', 'post-4']);
  assert.deepEqual(splits.exemptUserIds, [100]);
  const receipt = readOut(w, 'receipt.json');
  assert.equal(receipt.gates.powerUserCap, 1);
  assert.equal(receipt.gates.powerUserExemptCount, 1);
  assert.deepEqual(receipt.gates.powerUserExemptUserIds, [100]);
  assert.equal(receipt.gates.identityDisjoint, true);
  const threads = readOut(w, 'threads.json');
  assert.equal(threads['post-1'].eval, true);
  assert.equal(threads['post-2'].eval, false);
});

// --- Cycle 7: fail-closed split gate -------------------------------------

test('an empty eval side fails closed and writes nothing', () => {
  const w = world('empty-eval', {
    posts: [question(1, '|t|'), question(2, '|t|')],
  });
  // A zero eval fraction asks for no eval share, so the gate must reject it
  // rather than emit a corpus with an empty heldout side.
  const r = runWorld(w, ['--min-theme-questions', '1', '--eval-fraction', '0']);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_CORPUS_SPLIT_NO_EVAL_THREADS');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
  assert.equal(fs.existsSync(path.join(w.out, 'units.json')), false);
});

// --- Cycle 8: determinism ------------------------------------------------

test('two runs against the same dump are byte-identical', () => {
  const w = world('determinism', {
    posts: [
      question(1, '|t|', { OwnerUserId: '100' }),
      question(2, '|t|', { OwnerUserId: '100' }),
      question(3, '|t|', { OwnerUserId: '200' }),
    ],
    comments: [comment(10, 1, 'one'), comment(11, 2, 'two')],
  });
  const args = ['--min-theme-questions', '1'];
  assert.equal(runWorld(w, args).status, 0);
  const first = {};
  for (const name of ['units.json', 'threads.json', 'splits.json', 'receipt.json']) {
    first[name] = fs.readFileSync(path.join(w.out, name));
  }
  assert.equal(runWorld(w, args).status, 0);
  for (const name of Object.keys(first)) {
    assert.deepEqual(fs.readFileSync(path.join(w.out, name)), first[name], name);
  }
});

// --- Cycle 9: receipt schema and no unit text ----------------------------

test('the receipt records hashes, counts and gates but no unit text', () => {
  const w = world('receipt', {
    posts: [
      question(1, '|t|', { OwnerUserId: '100', Body: 'SECRET-BODY-MARKER' }),
      question(2, '|t|', { OwnerUserId: '200' }),
    ],
    comments: [comment(10, 1, 'SECRET-COMMENT-MARKER')],
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const raw = fs.readFileSync(path.join(w.out, 'receipt.json'), 'utf8');
  assert.ok(!raw.includes('SECRET-BODY-MARKER'));
  assert.ok(!raw.includes('SECRET-COMMENT-MARKER'));
  assert.ok(!raw.includes('\r'), 'the receipt must be LF only');
  const receipt = JSON.parse(raw);
  assert.equal(receipt.kind, 'weft-se-corpus-v1');
  assert.equal(receipt.seed, 20261130);
  assert.equal(receipt.dumpFiles['Posts.xml'].sha256,
    sha256(path.join(w.dump, 'Posts.xml')));
  assert.equal(receipt.dumpFiles['Comments.xml'].sha256,
    sha256(path.join(w.dump, 'Comments.xml')));
  for (const field of ['units', 'threads', 'questions', 'answers', 'comments', 'themes',
    'evalThreads', 'trainThreads', 'evalUnits', 'trainUnits', 'perThemeQuestions']) {
    assert.ok(field in receipt.counts, field);
  }
  assert.equal(receipt.counts.units, 3);
  assert.equal(receipt.counts.comments, 1);
  assert.equal(receipt.gates.identityDisjoint, true);
  assert.equal(receipt.gates.threadDisjoint, true);
  assert.equal(receipt.gates.minThemeQuestions, 1);
  assert.equal(receipt.droppedUnsupportedTagThreads, 0);
  assert.equal(receipt.args.minThemeQuestions, 1);
  assert.equal(typeof receipt.htmlDecodeMethod, 'string');
});

// --- Cycle 10: missing dump file -----------------------------------------

test('a missing dump file fails closed with a clear code', () => {
  const w = world('missing', {
    posts: [question(1, '|t|'), question(2, '|t|')],
    missing: ['Users.xml'],
  });
  const r = runWorld(w);
  assert.equal(r.status, 2);
  assert.equal(lastJson(r.stderr).error, 'WEFT_SE_CORPUS_DUMP_NOT_FOUND');
  assert.equal(fs.existsSync(path.join(w.out, 'receipt.json')), false);
});

// --- Cycle 11: dump one level down ---------------------------------------

test('dump files one level below the given directory are accepted', () => {
  const w = world('nested', {
    nested: true,
    posts: [question(1, '|t|'), question(2, '|t|')],
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const units = readOut(w, 'units.json');
  assert.deepEqual(Object.keys(units).sort(), ['post-1', 'post-2']);
});

// --- Cycle 12: smallest-component-first eval fill ------------------------

test('small components fill eval so the giant component stays in train', () => {
  const comments = [];
  for (let i = 0; i < 9; i += 1) {
    comments.push(comment(100 + i, 1, 'giant-one-' + i));
    comments.push(comment(110 + i, 2, 'giant-two-' + i));
  }
  const small = [];
  for (let id = 30; id < 40; id += 1) small.push(question(id, '|t|'));
  const w = world('giant', {
    posts: [
      // One giant component: user 100 owns both questions, and nine comments
      // per thread make it 20 units. Then ten 1-unit singleton threads.
      question(1, '|t|', { OwnerUserId: '100' }),
      question(2, '|t|', { OwnerUserId: '100' }),
      ...small,
    ],
    comments,
  });
  const r = runWorld(w, ['--min-theme-questions', '1']);
  assert.equal(r.status, 0, r.stderr);
  const splits = readOut(w, 'splits.json');
  // Smallest first: three singletons fill 3/30 = the 0.1 target exactly.
  assert.deepEqual(splits.evalThreadKeys, ['post-30', 'post-31', 'post-32']);
  assert.ok(splits.trainThreadKeys.includes('post-1'));
  assert.ok(splits.trainThreadKeys.includes('post-2'));
  assert.ok(!splits.evalThreadKeys.includes('post-1'));
  assert.ok(!splits.evalThreadKeys.includes('post-2'));
  assert.ok(Math.abs(splits.achievedEvalUnitShare - 0.1) < 1e-9);
  const receipt = readOut(w, 'receipt.json');
  assert.equal(receipt.counts.evalUnits, 3);
  assert.equal(receipt.counts.trainUnits, 27);
  assert.equal(receipt.counts.evalThreads, 3);
  assert.equal(receipt.counts.trainThreads, 9);
});
