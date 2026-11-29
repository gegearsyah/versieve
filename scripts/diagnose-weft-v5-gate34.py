#!/usr/bin/env python3
"""Diagnose the v5 gate 3 and gate 4 shortfalls (issue #59 follow-up).

Gate 3: re-scores the v5 eval with the fp32 specialist, reproduces the
Learn-Then-Test sweep at the shipped seed, and measures the score geometry
(bimodality at 0.5, the negative block below the boundary, the per-type
composition of answered pairs and false merges, and the coverage a 60
percent target would cost).

Gate 4: unpacks the OOD bank shipped inside the int4 artifact, scores
coverage-eval docs and university-campus heldout docs against it with the
frozen base's raw mean-pooled embeddings, and compares the two
distributions (flag rates at the shipped threshold, the threshold that
would flag half the heldout, and the direct 1-NN separation check: are
heldout docs as close to coverage docs as coverage docs are to each
other in the base embedding space).

One JSON receipt (default results/weft-v5-gate34-diagnosis.json); every
number is mechanically computed, no model claims. The conformal numbers
here come from fp32 scores, so they match the export receipt's int4
numbers to rounding, not exactly; the geometry verdicts do not depend on
the int4 rounding.

Usage:
  python scripts/diagnose-weft-v5-gate34.py \
    --model-dir models/weft-specialist \
    --eval-jsonl results/weft-training-pairs-fullscale-live-v5/eval.jsonl \
    --heldout-jsonl results/weft-training-pairs-fullscale-live-v5/heldout-eval.jsonl \
    --int4-onnx models/weft-specialist-quantized-v5/weft-int4.onnx \
    --out results/weft-v5-gate34-diagnosis.json
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import random
import struct
import sys
from pathlib import Path

os = None  # imported late to keep the header honest


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def binom_cdf(k, n, p):
    """The export script's stable form, verbatim semantics (tail-summed)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    term = math.exp(n * math.log1p(-p))
    total = term
    for i in range(k):
        term *= p / (1.0 - p) * ((n - i) / (i + 1))
        total += term
        if term == 0.0:
            break
    return min(1.0, total)


def conformal_ltt(labels, scores, alphas, calib_frac, delta, seed):
    """The export script's rule, verbatim semantics, on numpy arrays."""
    rng = random.Random(seed)
    order = list(range(len(labels)))
    rng.shuffle(order)
    cut = max(1, min(len(labels) - 1, int(round(len(labels) * calib_frac))))
    cal = sorted([(labels[i], scores[i]) for i in order[:cut]], key=lambda p: -p[1])
    test = [(labels[i], scores[i]) for i in order[cut:]]
    n_cal = len(cal)
    out = []
    for alpha in alphas:
        best = {"alpha": alpha, "certified": False, "threshold": None,
                "coverage": 0.0, "falseMergeRate": 0.0}
        best_cov = 0.0
        tp = fp = 0
        idx = 0
        while idx < n_cal:
            t = cal[idx][1]
            while idx < n_cal and cal[idx][1] == t:
                if cal[idx][0]:
                    tp += 1
                else:
                    fp += 1
                idx += 1
            coverage = (tp + fp) / n_cal
            if coverage <= best_cov:
                continue
            if binom_cdf(fp, n_cal, alpha) <= delta:
                ttp = sum(1 for lab, s in test if s >= t and lab)
                tfp = sum(1 for lab, s in test if s >= t and not lab)
                best = {"alpha": alpha, "certified": True, "threshold": float(t),
                        "coverage": (ttp + tfp) / len(test) if test else 0.0,
                        "falseMergeRate": tfp / (ttp + tfp) if (ttp + tfp) else 0.0}
                best_cov = coverage
        out.append(best)
    return out, cal, test


def main() -> int:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    global os
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/weft-specialist")
    ap.add_argument("--eval-jsonl",
                    default="results/weft-training-pairs-fullscale-live-v5/eval.jsonl")
    ap.add_argument("--heldout-jsonl",
                    default="results/weft-training-pairs-fullscale-live-v5/heldout-eval.jsonl")
    ap.add_argument("--int4-onnx",
                    default="models/weft-specialist-quantized-v5/weft-int4.onnx")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/weft-v5-gate34-diagnosis.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    trainer = load_module("weft_trainer", root / "scripts" / "train-weft-specialist.py")
    base_id = "sentence-transformers/all-MiniLM-L6-v2"

    rows = read_rows(Path(args.eval_jsonl))
    held_rows = read_rows(Path(args.heldout_jsonl))
    labels = np.array([r["label"] == "positive" for r in rows])
    types = [r["pairType"] for r in rows]

    tokenizer = AutoTokenizer.from_pretrained(base_id)
    base = AutoModel.from_pretrained(base_id)
    model = trainer.build_model(base, 128, 256)
    model.load_state_dict(torch.load(Path(args.model_dir) / "model.pt",
                                     map_location="cpu", weights_only=True))
    model.eval().to(args.device)

    def encode_chunked(texts):
        # model.encode takes the whole list in one forward; chunk it so an
        # 8GB GPU fits (the gate script gets away with it by encoding on cpu)
        pooled_all = []
        with torch.no_grad():
            for s in range(0, len(texts), 64):
                enc = model.encode(tokenizer, texts[s:s + 64], 128, args.device)
                pooled_all.append(enc["pooled"])
        return torch.cat(pooled_all)

    def link_scores(score_rows):
        texts = sorted({r["textA"] for r in score_rows} | {r["textB"] for r in score_rows})
        idx = {t: i for i, t in enumerate(texts)}
        with torch.no_grad():
            pooled = encode_chunked(texts)
            ai = torch.tensor([idx[r["textA"]] for r in score_rows], device=args.device)
            cj = torch.tensor([idx[r["textB"]] for r in score_rows], device=args.device)
            fwd = model.link_logits(pooled[ai], pooled[cj]).sigmoid()
            bwd = model.link_logits(pooled[cj], pooled[ai]).sigmoid()
        return ((fwd + bwd) / 2.0).cpu().numpy()

    scores = link_scores(rows)
    n = len(rows)
    pos_rate = float(labels.mean())

    # ---- Gate 3 geometry -------------------------------------------------
    edges = np.linspace(0.0, 1.0, 21)
    hist, _ = np.histogram(scores, bins=edges)
    hist_by_label = [np.histogram(scores[labels], bins=edges)[0].tolist(),
                     np.histogram(scores[~labels], bins=edges)[0].tolist()]

    # Full-eval threshold sweep (no split): coverage and false-merge rate.
    sweep = []
    for t in np.unique(np.round(scores, 4)):
        answered = scores >= t
        tp = int((answered & labels).sum())
        fp = int((answered & ~labels).sum())
        sweep.append({"threshold": float(t), "coverage": float(answered.mean()),
                      "falseMergeRate": fp / max(1, tp + fp)})
    cov_at_fmr05 = max((s for s in sweep if s["falseMergeRate"] <= 0.05),
                       key=lambda s: s["coverage"], default=None)
    t60 = min((s for s in sweep if s["coverage"] >= 0.60), key=lambda s: s["threshold"],
              default=None)

    # Per-type composition around the 0.5 boundary.
    block = {}
    for pt in sorted(set(types)):
        m = np.array([t == pt for t in types])
        block[pt] = {
            "pairs": int(m.sum()),
            "positives": int(labels[m].sum()),
            "in45to50": int(((scores[m] >= 0.45) & (scores[m] < 0.5)).sum()),
            "in50to55": int(((scores[m] >= 0.5) & (scores[m] < 0.55)).sum()),
            "answeredAt05": int((scores[m] >= 0.5).sum()),
            "falseMergesAt05": int(((scores[m] >= 0.5) & ~labels[m]).sum()),
        }

    conformal, cal, test = conformal_ltt(labels, scores, [0.05, 0.10], 0.5, 0.05,
                                         args.seed)
    # Per-type breakdown of the test half at the certified thresholds.
    test_idx = [i for i in range(n)]
    # reproduce the split to map test-half rows back to types
    rng = random.Random(args.seed)
    order = list(range(n))
    rng.shuffle(order)
    cut = max(1, min(n - 1, int(round(n * 0.5))))
    test_set = set(order[cut:])
    for c in conformal:
        t = c["threshold"]
        fm = {}
        for pt in sorted(set(types)):
            m = np.array([i in test_set and types[i] == pt for i in range(n)])
            answered = m & (scores >= t)
            fmel = answered & ~labels
            if answered.sum() or m.sum():
                fm[pt] = {"answered": int(answered.sum()),
                          "falseMerges": int(fmel.sum()),
                          "testPairs": int(m.sum())}
        c["perTypeTestHalf"] = fm

    # ---- Gate 4 tripwire -------------------------------------------------
    import onnx
    m4 = onnx.load(args.int4_onnx)
    props = {p.key: p.value for p in m4.metadata_props}
    blob = base64.b64decode(props["ood_bank"])
    threshold = json.loads(props["ood_threshold"])
    magic, k, dim = struct.unpack("<4sII", blob[:12])
    body = blob[12:]
    q = np.frombuffer(body[:k * dim], dtype=np.int8).reshape(k, dim).astype(np.float32)
    scales = np.frombuffer(body[k * dim:], dtype="<f4")
    centers = q * scales[:, None]

    def raw_pool(texts):
        out = []
        base_enc = model.base
        base_enc.eval()
        with torch.no_grad():
            for s in range(0, len(texts), 64):
                batch = texts[s:s + 64]
                enc = tokenizer(batch, padding=True, truncation=True, max_length=128,
                                return_tensors="pt").to(args.device)
                mask = enc["attention_mask"]
                h = base_enc(**enc).last_hidden_state
                pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    eval_texts = sorted({r["textA"] for r in rows} | {r["textB"] for r in rows})
    held_texts = sorted({r["textA"] for r in held_rows} | {r["textB"] for r in held_rows})
    ev_vec = raw_pool(eval_texts)
    hd_vec = raw_pool(held_texts)
    ev_trip = ev_vec @ centers.T
    hd_trip = hd_vec @ centers.T
    ev_score = ev_trip.max(axis=1)
    hd_score = hd_trip.max(axis=1)

    def stats(v):
        return {"docs": int(len(v)), "mean": float(v.mean()),
                "p5": float(np.percentile(v, 5)), "median": float(np.median(v)),
                "min": float(v.min()), "max": float(v.max())}

    # The export script's ood_threshold_from_eval ravels the doc x centroid
    # matrix, so its threshold and pass/flag rates are ENTRY-level statistics
    # over all (doc, centroid) similarities. Record both semantics.
    ev_entries = ev_trip.ravel()
    hd_entries = hd_trip.ravel()
    entry_level = {
        "note": "the shipped threshold is the 5th percentile of ALL doc-centroid "
                "similarity entries (the export script ravels the matrix), not a "
                "per-document statistic; the docstring's per-doc reading and the "
                "shipped threshold disagree",
        "evalEntries": {"count": int(len(ev_entries)),
                        "p5": float(np.percentile(ev_entries, 5)),
                        "flagRateAtShipped": float((ev_entries < threshold).mean())},
        "heldoutEntries": {"count": int(len(hd_entries)),
                           "p5": float(np.percentile(hd_entries, 5)),
                           "flagRateAtShipped": float((hd_entries < threshold).mean())},
        "docLevel": {
            "note": "per-document max similarity to the bank; the shipped threshold "
                    "0.1338-style value flags nothing under this reading (every "
                    "English doc's nearest centroid is far closer than that)",
            "evalFlagRateAtShipped": float((ev_score < threshold).mean()),
            "heldoutFlagRateAtShipped": float((hd_score < threshold).mean()),
            "evalP5DocMax": float(np.percentile(ev_score, 5)),
            "heldoutP5DocMax": float(np.percentile(hd_score, 5)),
        },
    }

    # The threshold that would flag half the heldout, and its eval cost.
    t_flag50 = float(np.percentile(hd_score, 50))
    eval_pass_at_t50 = float((ev_score >= t_flag50).mean())

    # Direct separation check in the base space: 1-NN cosine of heldout docs
    # to coverage docs vs coverage docs to coverage docs (sampled).
    rng2 = np.random.default_rng(args.seed)
    ev_sample_idx = rng2.choice(len(ev_vec), size=min(2000, len(ev_vec)), replace=False)
    ev_sample = ev_vec[ev_sample_idx]
    hd_nn = (hd_vec @ ev_sample.T).max(axis=1)
    ev_nn = []
    for i in range(0, len(ev_sample), 256):
        sims = ev_sample[i:i + 256] @ ev_sample.T
        for r in range(sims.shape[0]):
            sims[r, i + r] = -1.0  # drop self
        ev_nn.append(sims.max(axis=1))
    ev_nn = np.concatenate(ev_nn)

    result = {
        "kind": "weft-v5-gate34-diagnosis",
        "instrument": "fp32 v5 specialist (conformal geometry) and the frozen base raw "
                      "mean-pooled embeddings against the bank shipped in the int4 "
                      "artifact (tripwire); mechanically computed",
        "seed": args.seed,
        "gate3": {
            "evalPairs": n, "evalPositives": int(labels.sum()),
            "evalPositiveRate": pos_rate,
            "scoreHistogram": {"edges": edges.tolist(), "all": hist.tolist(),
                               "positives": hist_by_label[0], "negatives": hist_by_label[1]},
            "massIn045to05": {
                "positives": int(((scores >= 0.45) & (scores < 0.5) & labels).sum()),
                "negatives": int(((scores >= 0.45) & (scores < 0.5) & ~labels).sum())},
            "maxCoverageAtFmrLe05OnFullEval": cov_at_fmr05,
            "thresholdReaching60PctCoverage": t60,
            "perTypeBoundaryComposition": block,
            "conformalReproduction": conformal,
            "autoMergeCeilingNote": "the rule answers above-threshold pairs only, so "
                                     "coverage is bounded by the eval positive rate "
                                     "plus whatever negatives the bound tolerates",
            "twoSidedRule": {
                "note": "the same scores read two-sided: auto-merge at the "
                         "FMR<=0.05 threshold, auto-reject below 0.45, abstain in "
                         "between; coverage and error rates recomputed from the same "
                         "score vector, no retraining",
                "autoMergeThreshold": cov_at_fmr05 and cov_at_fmr05["threshold"],
                "autoRejectThreshold": 0.45,
                "answered": float(((scores >= (cov_at_fmr05 or {"threshold": 0.5})["threshold"])
                                   | (scores < 0.45)).mean()),
                "autoMerged": int((scores >= (cov_at_fmr05 or {"threshold": 0.5})["threshold"]).sum()),
                "falseMerges": int(((scores >= (cov_at_fmr05 or {"threshold": 0.5})["threshold"])
                                    & ~labels).sum()),
                "autoRejected": int((scores < 0.45).sum()),
                "falseRejects": int(((scores < 0.45) & labels).sum()),
                "abstained": int(((scores >= 0.45)
                                  & (scores < (cov_at_fmr05 or {"threshold": 0.5})["threshold"])).sum()),
            },
        },
        "gate4": {
            "bank": {"k": int(k), "dim": int(dim), "threshold": threshold},
            "evalTripwire": stats(ev_score),
            "heldoutTripwire": stats(hd_score),
            "flagRateEvalAtShippedThreshold": float((ev_score < threshold).mean()),
            "flagRateHeldoutAtShippedThreshold": float((hd_score < threshold).mean()),
            "thresholdFlaggingHalfHeldout": t_flag50,
            "evalPassRateAtThatThreshold": eval_pass_at_t50,
            "semantics": entry_level,
            "oneNNToCoverageDocs": {
                "heldoutMean": float(hd_nn.mean()), "heldoutP5": float(np.percentile(hd_nn, 5)),
                "coverageMean": float(ev_nn.mean()), "coverageP5": float(np.percentile(ev_nn, 5)),
                "note": "cosine of each doc to its nearest coverage doc (sample 2000); "
                        "if the heldout distribution sits inside the coverage spread, "
                        "the base embedding space carries no profile signal the kNN "
                        "tripwire could use"},
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out),
                      "posRate": pos_rate,
                      "covAtFmr05": cov_at_fmr05 and cov_at_fmr05["coverage"],
                      "t60": t60 and {"threshold": t60["threshold"], "fmr": t60["falseMergeRate"]},
                      "heldoutFlagRate": result["gate4"]["flagRateHeldoutAtShippedThreshold"],
                      "heldoutNN": result["gate4"]["oneNNToCoverageDocs"]["heldoutMean"],
                      "coverageNN": result["gate4"]["oneNNToCoverageDocs"]["coverageMean"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
