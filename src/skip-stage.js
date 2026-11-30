import { runGraphCoupledConformalRedaction } from './perceive.js';
import { PortableDocumentGraph } from './graph-wasm.js';
import {
  loadWeftThemeScorer,
  shortlistPairs,
  agglomerateThemeNodes,
  DEFAULT_THEME_POLICY,
} from './weft-theme-linker.js';

const typedError = (code, message) => {
  const err = new Error(`${code}: ${message}`);
  err.code = code;
  return err;
};

/**
 * Skip-stage entry point: "I already have a dataset, just redact it."
 * Thin wrapper over the GC-CRC redaction stage (Stage 3A/3B). Accepts blocks in the
 * exact shape the stage consumes, plus plain strings and { text } objects.
 */
export function redactDataset(dataset, options = {}) {
  if (!Array.isArray(dataset) || dataset.length === 0) {
    throw typedError('SKIP_STAGE_EMPTY_DATASET', 'redactDataset: expected a non-empty array of blocks');
  }
  const blocks = dataset.map((blk, i) => {
    if (typeof blk === 'string') return { source: `dataset-${i}`, text: blk };
    if (blk && typeof blk === 'object') {
      // Fail closed: masked text fed back through Stage 3A would rescan placeholders.
      if (blk.maskedText !== undefined || blk.masked_text !== undefined) {
        throw typedError(
          'SKIP_STAGE_MASKED_INPUT',
          `redactDataset: block ${i} already carries masked text; pass raw text (or originalText) instead`
        );
      }
      if (blk.text == null) {
        throw typedError('SKIP_STAGE_BAD_BLOCK', `redactDataset: block ${i} has no text`);
      }
      return { source: `dataset-${i}`, ...blk };
    }
    throw typedError('SKIP_STAGE_BAD_BLOCK', `redactDataset: block ${i} is neither a string nor a {text} object`);
  });
  const result = runGraphCoupledConformalRedaction(blocks, options);
  const summary = {
    blockCount: result.blocks.length,
    piiTotal: result.blocks.reduce((s, b) => s + (b.piiCount || 0), 0),
    secretTotal: result.blocks.reduce((s, b) => s + (b.secretCount || 0), 0),
  };
  return { ...result, summary };
}

/**
 * Skip-stage entry point: "my data is already redacted/clean, just link and theme it."
 * Indexes documents (every block is honoured as preRedacted so the graph never re-masks)
 * and, when options.themeLinking is set (true or a config object, same convention as
 * perceiveMulti), runs the Weft theme pass over one chunk per indexed passage.
 */
export async function linkDataset(documents, options = {}) {
  if (!Array.isArray(documents) || documents.length === 0) {
    throw typedError('SKIP_STAGE_NO_DOCUMENTS', 'linkDataset: expected a non-empty array of documents { source, blocks }');
  }
  const normalized = documents.map((doc, di) => ({
    ...doc,
    source: String(doc.source || `dataset-${di}`),
    blocks: (doc.blocks || []).map((blk) => ({
      ...blk,
      text: blk.text ?? blk.maskedText ?? blk.masked_text,
      preRedacted: true,
    })),
  }));
  const graph = new PortableDocumentGraph({
    workspaceSalt: options.workspaceSalt,
    ...(options.engine ? { engine: options.engine } : {}),
  });
  const graphSummary = graph.indexDocuments(normalized, options.artifacts);

  const themeOpt = options.themeLinking;
  if (!themeOpt) return { graphSummary };

  // Fail closed before scoring: shortlistPairs never pairs chunks from the same source,
  // so a single-source corpus would silently produce zero links.
  const chunks = graph.passages.map((p, i) => ({
    id: `chunk_${i + 1}`,
    source: p.props?.source || 'dataset',
    text: p.text_redacted,
    entityIds: graph.entitiesByPas.get(p.node_id) || [],
  }));
  if (new Set(chunks.map((c) => c.source)).size < 2) {
    throw typedError(
      'SKIP_STAGE_SINGLE_SOURCE_THEME',
      'linkDataset: theme linking needs blocks from at least two distinct sources; shortlistPairs never pairs chunks from the same source, so this run would silently yield zero links'
    );
  }
  const cfg = themeOpt === true ? {} : themeOpt;
  const policy = { ...DEFAULT_THEME_POLICY, ...(cfg.policy || {}) };
  const scorer = await loadWeftThemeScorer(cfg);
  const candidates = shortlistPairs(chunks, policy.shortlistN);
  const scores = await scorer.scorePairs(candidates);
  const links = candidates.map((c, i) => ({
    a: c.a,
    b: c.b,
    linkProb: scores[i].linkProb,
    themeSim: scores[i].themeSim,
    decision:
      scores[i].linkProb >= policy.joinThreshold && scores[i].themeSim >= policy.simFloor ? 'join' : 'abstain',
  }));
  const theme = { ...agglomerateThemeNodes(links, { ...policy, modelSha256: scorer.modelSha256 }), links };
  return { graphSummary, theme };
}
