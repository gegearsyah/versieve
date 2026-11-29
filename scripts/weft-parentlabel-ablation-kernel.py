#!/usr/bin/env python3
"""Kaggle kernel: the parent-label ablation for the graph-aware A/B (issue #75).

Runs on Kaggle 2x Tesla T4 with internet on. Trains ONE arm: the parent-rung
label rule (same parent cluster = positive, cross-parent = negative, hard
negatives mined from the cross-parent tail at cosine >= 0.55). The stitched
baseline is NOT retrained: the v2 kernel already produced its model, ledger
entry, and committed gate receipt, and retraining it would spend GPU quota
the weekly budget no longer covers. The comparison is arm-vs-arm on the same
committed instruments; the stitched numbers come from the v2 kernel host and
that cross-host disclosure is recorded in the verdict note, not here.

Usage (Kaggle, script kernel): run top to bottom. Nothing here runs locally;
the local lane scripts stay fail-closed without a GPU.
"""
import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

BRANCH = "weft-corpus-v5"
REPO_URL = "https://github.com/gegearsyah/versieve.git"
WORK = "/kaggle/working"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STITCHED_DIR = "results/weft-training-pairs-fullscale-live-v5"
ABLATION_DIR = "results/weft-training-pairs-parentlabel-v5"
EVAL_JSONL = f"{STITCHED_DIR}/eval.jsonl"
HELDOUT_JSONL = f"{STITCHED_DIR}/heldout-eval.jsonl"
EPOCHS = "10"
SEED = "20261130"
ARM = {"name": "parentlabel", "ticket": "AB2-parentlabel-10ep",
       "data": f"{ABLATION_DIR}/train.jsonl",
       "gz": f"{ABLATION_DIR}/train.jsonl.gz",
       "model_dir": "models/weft-ab2-parentlabel"}


def log(msg):
    print(f"[weft-ab2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    log(" ".join(str(c) for c in cmd))
    result = subprocess.run([str(c) for c in cmd], **kw)
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit {result.returncode}: {cmd}")
    return result


# 1. Environment probe.
import platform
import torch  # noqa: E402
import transformers  # noqa: E402

log(platform.platform())
print(torch.__version__, torch.version.cuda, transformers.__version__)
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

# 2. Clone the branch (shallow; the gz train set rides in git).
repo = f"{WORK}/versieve"
if not os.path.isdir(repo):
    run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, repo])
os.chdir(repo)
log(f"HEAD: {subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}")

# 3. Base encoder plus the W1 harness static baseline snapshot; the trainer
#    never downloads itself.
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download(BASE_MODEL)
snapshot_download("minishlab/potion-base-32M")
log("snapshots ready")

# 4. Decompress the ablation train set and pre-flight it under load_pairs.
if not os.path.isfile(ARM["data"]):
    with gzip.open(ARM["gz"], "rb") as src, open(ARM["data"], "wb") as dst:
        shutil.copyfileobj(src, dst)
run([sys.executable, "-c",
     f"import importlib.util; spec=importlib.util.spec_from_file_location('t','scripts/train-weft-specialist.py');"
     f"m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
     f"pairs=m.load_pairs(__import__('pathlib').Path('{ARM['data']}')); print('{ARM['name']}', len(pairs))"])
log("pre-flight ok")

# 5. Train the ablation arm, identical recipe to both v2 arms.
run([sys.executable, "scripts/train-weft-specialist.py",
     "--device", "cuda", "--epochs", EPOCHS, "--seed", SEED, "--lr-base", "0",
     "--train-data", ARM["data"], "--ticket", ARM["ticket"],
     "--data-scale", "live-v5-fullscale",
     "--model-dir", ARM["model_dir"],
     "--out", f"{WORK}/ledger-weft-ab2-parentlabel.json"])
log("arm trained")

# 6. Gate evaluation on the shared instruments (identical to the v2 run).
run([sys.executable, "scripts/evaluate-weft-v5-gates.py",
     "--model-dir", ARM["model_dir"],
     "--eval-jsonl", EVAL_JSONL, "--heldout-jsonl", HELDOUT_JSONL,
     "--out", f"{WORK}/gate-eval-ab2-parentlabel.json"])
log("gates evaluated")


# 7. Mid-band negative mass diagnostic (reported, never gated).
def midband(model_dir, rows):
    import numpy as np
    spec = importlib.util.spec_from_file_location("gates", "scripts/evaluate-weft-v5-gates.py")
    gates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gates)
    trainer_spec = importlib.util.spec_from_file_location("trainer", "scripts/train-weft-specialist.py")
    trainer = importlib.util.module_from_spec(trainer_spec)
    trainer_spec.loader.exec_module(trainer)
    from transformers import AutoModel, AutoTokenizer
    import torch as _torch
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModel.from_pretrained(BASE_MODEL)
    model = trainer.build_model(base, 128, 256)
    model.load_state_dict(_torch.load(f"{model_dir}/model.pt", map_location="cpu", weights_only=True))
    model.eval()
    labels = np.array([r["label"] == "positive" for r in rows])
    scores = gates.link_scores(model, tokenizer, rows)
    neg = scores[~labels]
    return {"pairs": int(len(rows)), "positives": int(labels.sum()),
            "negatives": int(len(neg)),
            "midBandNegativeShare": float(((neg >= 0.45) & (neg < 0.55)).mean()),
            "negativesUnder050": int((neg < 0.50).sum()),
            "negatives050to055": int(((neg >= 0.50) & (neg < 0.55)).sum())}


eval_rows = [json.loads(line) for line in open(EVAL_JSONL, encoding="utf-8") if line.strip()]
heldout_rows = [json.loads(line) for line in open(HELDOUT_JSONL, encoding="utf-8") if line.strip()]
diagnostic = {"eval": midband(ARM["model_dir"], eval_rows),
              "heldout": midband(ARM["model_dir"], heldout_rows)}
with open(f"{WORK}/midband-diagnostic-ab2.json", "w", encoding="utf-8") as fh:
    json.dump({"kind": "weft-ab2-midband-diagnostic",
               "definition": "share of negatives with link score in [0.45, 0.55), per instrument; reported diagnostic, never gated",
               "arm": diagnostic}, fh, indent=2)
    fh.write("\n")
log("mid-band computed")

# 8. Decision-rule table against the committed v2 stitched receipt, printed to
#    the log. The formal verdict is written locally from the artifacts.
def pick(receipt):
    return {"gate1": receipt["gate1WithinCoverage"]["f1"],
            "gate2": receipt["gate2HeldoutShape"]["f1"],
            "strata": receipt["hardBuckets"]["strata-paraphrase"]["linkHead"]["f1"],
            "gate6": receipt["gate6NonKnowledge"]["non-knowledge-negative"]["falseLinkRateAtGate1Threshold"]}


stitched_v2 = pick(json.load(open("results/weft-gate-eval-ab-stitched.json", encoding="utf-8")))
ab2 = pick(json.load(open(f"{WORK}/gate-eval-ab2-parentlabel.json", encoding="utf-8")))
log("DECISION TABLE stitched(v2) vs parentlabel: " + json.dumps(
    {k: {"stitched": round(stitched_v2[k], 4), "ab2": round(ab2[k], 4),
         "delta": round(ab2[k] - stitched_v2[k], 4)} for k in stitched_v2}))

# 9. Copy the trained model dir to the working output so the run is auditable.
dst = f"{WORK}/weft-ab2-parentlabel"
if os.path.isdir(dst):
    shutil.rmtree(dst)
shutil.copytree(ARM["model_dir"], dst)
log("done: outputs under /kaggle/working")
