// Engine bridge for the structure-link closure bench.
// Modes:
//   cluster : {unitIds, pairScores:[[i,j,s],...], provenance:[[i,j],...]|null, tauPivot, tauLatch, tauCore}
//             -> {clusters:[[unitId,...],...], rings:[{orderedIds,pivotId},...]}
//   retrieve: {rings, seeds:[[seedId,k,[fallbackIds]],...]}
//             -> {retrieval:[[unitId,...],...]}
import { readFileSync, writeFileSync } from 'node:fs';
import {
  pivotWitnessedCluster,
  compileConcentricRingAssembly,
  RingKnowledgeIndex,
} from '../src/weft-v2-ring-engine.js';

const req = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const outPath = process.argv[3];

if (req.mode === 'retrieve') {
  const index = new RingKnowledgeIndex(req.rings);
  const retrieval = req.seeds.map(([seedId, , flatRanking]) => index.retrieve(seedId, 4, flatRanking || []).selectedIds);
  writeFileSync(outPath, JSON.stringify({ retrieval }));
} else {
  const ids = req.unitIds;
  const pairScores = req.pairScores.map(([i, j, s]) => ({ a: ids[i], b: ids[j], score: s }));
  const provenancePairs = req.provenance ? req.provenance.map(([i, j]) => [ids[i], ids[j]]) : null;
  const clusters = pivotWitnessedCluster(ids, pairScores, {
    tauPivot: req.tauPivot,
    tauLatch: req.tauLatch,
    tauCore: req.tauCore,
    provenancePairs,
    maxTrapPenalty: 0.15,
    hubClearanceMargin: req.hubClearanceMargin ?? 0.08,
    maxClusterSize: req.maxClusterSize ?? 24,
  });
  // Plain documents: every passage is "neither", so roles are pinned and no text is passed.
  const units = ids.map((id) => ({ id, role: 'PIVOT', source: null, text: '' }));
  const assembly = compileConcentricRingAssembly(units, clusters, pairScores, { maxCharsPerDoc: 4096 });
  writeFileSync(outPath, JSON.stringify({ clusters, rings: assembly.rings }));
}
