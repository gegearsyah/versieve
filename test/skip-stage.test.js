import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { redactDataset, linkDataset } from '../src/skip-stage.js';
import { PortableDocumentGraph } from '../src/graph-wasm.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// Same gating convention as test/weft-theme-nodes-and-erasure.test.js: the theme pass
// needs the local (git-untracked) Weft artifact and onnxruntime-node, both absent on
// portable CI where the scored happy path is skipped.
const THEME_ARTIFACT = path.resolve(__dirname, '../models/weft-specialist-quantized/weft-int4.onnx');
const themeRunnable = fs.existsSync(THEME_ARTIFACT);

test('skip-stage redactDataset: masks known PII end-to-end and normalizes string/{text} blocks', () => {
  const res = redactDataset(
    [
      'Raw customer contact: Dr. Elena Vance (elena.vance@acme.com) signed the Q4 schedule.',
      {
        text: 'The applicant, Mr. Markus Pentikainen, lodged application 11882/10.',
        neuralSpans: [{ start: 15, end: 34, type: 'PERSON', score: 0.91 }],
      },
    ],
    { workspaceSalt: 'test-skip-stage-redact' }
  );

  assert.equal(res.summary.blockCount, 2);
  assert.ok(res.summary.piiTotal + res.summary.secretTotal >= 1, 'summary must count masked entities');
  assert.ok(res.blocks.every((b) => b.maskedText && b.gateAction), 'blocks carry the full redaction-stage shape');
  assert.doesNotMatch(res.blocks[1].maskedText, /Pentikainen/, 'neural-span PERSON must be masked');
  assert.ok(res.anchorPoolSize >= 1);
});

test('skip-stage redactDataset: fails closed on empty input, maskedText input, and non-objects', () => {
  assert.throws(() => redactDataset([]), /SKIP_STAGE_EMPTY_DATASET/);

  // Feeding masked output back would rescan the placeholders through Stage 3A
  assert.throws(
    () => redactDataset([{ text: 'Dr. Elena Vance', maskedText: '<PII:PERSON_a1> signed' }]),
    (err) => {
      assert.match(err.message, /SKIP_STAGE_MASKED_INPUT/);
      assert.match(err.message, /raw text/);
      return true;
    }
  );

  assert.throws(() => redactDataset([{ noTextHere: true }]), /SKIP_STAGE_BAD_BLOCK/);
  assert.throws(() => redactDataset([42]), /SKIP_STAGE_BAD_BLOCK/);
});

test('skip-stage linkDataset: honours preRedacted blocks without re-masking and returns the graph summary', async () => {
  const res = await linkDataset(
    [
      {
        source: 'notes/a.md',
        blocks: [
          { maskedText: '<PII:PERSON_a1> met the auditors on Monday.' },
          { text: 'Compliance review covers Project Falcon for the quarter.' },
        ],
      },
      {
        source: 'notes/b.md',
        blocks: [{ text: 'Reach alice.vance@acme.org about the audit findings.' }],
      },
    ],
    { workspaceSalt: 'test-skip-stage-link' }
  );

  assert.equal(res.graphSummary.wasmBackend, 'versieve_graph.wasm');
  assert.ok(res.graphSummary.nodeCount > 0 && res.graphSummary.edgeCount > 0);
  assert.ok(!('theme' in res), 'no theme pass without options.themeLinking');
  // The vault never saw raw text, so no ENTITY nodes may exist: preRedacted blocks were
  // indexed as-is and their <PII:...> placeholders survive into the graph un-rescanned.
  assert.equal(res.graphSummary.entities.length, 0, 'graph must not re-mask preRedacted blocks');

  // Guard the assertion above: an identically-shaped block WITHOUT preRedacted is masked.
  const control = new PortableDocumentGraph({ workspaceSalt: 'test-skip-stage-link' });
  const controlSummary = control.indexDocuments([
    { source: 'ctrl.md', blocks: [{ text: 'Reach alice.vance@acme.org about the audit findings.' }] },
  ]);
  assert.ok(controlSummary.entities.length > 0, 'control: the graph does mask non-preRedacted text');

  // Single source is fine when theme linking is off
  const solo = await linkDataset(
    [{ source: 'solo.md', blocks: [{ text: 'Single source is fine without theme linking.' }] }],
    { workspaceSalt: 'test-skip-stage-link' }
  );
  assert.ok(solo.graphSummary.nodeCount > 0);
});

test('skip-stage linkDataset: fails closed on single-source theme requests', async () => {
  await assert.rejects(
    () =>
      linkDataset(
        [
          { source: 'one.md', blocks: [{ text: 'Only one distinct source here.' }] },
          { source: 'one.md', blocks: [{ text: 'Second document, same source.' }] },
        ],
        { themeLinking: true, workspaceSalt: 'test-skip-stage-link' }
      ),
    (err) => {
      assert.equal(err.code, 'SKIP_STAGE_SINGLE_SOURCE_THEME');
      assert.match(err.message, /shortlistPairs never pairs chunks from the same source/);
      return true;
    }
  );

  await assert.rejects(() => linkDataset([], {}), /SKIP_STAGE_NO_DOCUMENTS/);
});

test('skip-stage linkDataset: two-source theme linking runs the Weft theme pass', { skip: !themeRunnable && 'W5/W6 real-artifact path not runnable on this box: artifact absent' }, async (t) => {
  // On this box the artifact exists; on CI it throws the typed weights error instead of
  // silently returning zero links.
  const docs = [
    { source: 'themed/a.md', blocks: [{ text: 'Theme linking across documents shares compliance vocabulary.' }] },
    { source: 'themed/b.md', blocks: [{ text: 'Theme linking shares the compliance vocabulary across documents.' }] },
  ];
  let res;
  try {
    res = await linkDataset(docs, { themeLinking: true, workspaceSalt: 'test-skip-stage-link' });
  } catch (err) {
    if (err.code === 'WEFT_THEME_WEIGHTS_MISSING' || err.code === 'WEFT_THEME_RUNTIME_MISSING') {
      return t.skip(`W5/W6 real-artifact path not runnable on this box (${err.code})`);
    }
    throw err;
  }
  assert.ok(res.theme, 'theme pass returns the theme result');
  assert.ok(Array.isArray(res.theme.nodes) && res.theme.nodes.length > 0);
  assert.ok(Array.isArray(res.theme.links) && res.theme.links.length > 0, 'cross-source pairs get shortlisted');
});
