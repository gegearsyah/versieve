#!/usr/bin/env python3
"""Kaggle kernel: the graph-aware vs stitched A/B, both arms in one run (issue #75).

Runs on Kaggle 2x Tesla T4 with internet on. Clones the weft-corpus-v5 branch,
downloads the frozen MiniLM base on Kaggle's pipe, decompresses both train
sets, then trains both arms sequentially with the identical recipe (10 epochs,
frozen base, seed 20261130, disclosed deviation from the 20-epoch release
recipe; the verdict is arm-vs-arm, never arm-vs-release), evaluates each arm
on the shared committed instruments, and writes per-arm ledger files, gate
receipts, and a mid-band diagnostic to /kaggle/working.

Arm order is binding: stitched (the baseline) runs before graph-aware, so if
the session dies the baseline exists.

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
GRAPHAWARE_DIR = "results/weft-training-pairs-graphaware-v5"
EVAL_JSONL = f"{STITCHED_DIR}/eval.jsonl"
HELDOUT_JSONL = f"{STITCHED_DIR}/heldout-eval.jsonl"
EPOCHS = "10"
SEED = "20261130"
ARMS = [
    {"name": "stitched", "ticket": "AB-stitched-10ep", "data": f"{STITCHED_DIR}/train.jsonl",
     "gz": f"{STITCHED_DIR}/train.jsonl.gz", "model_dir": "models/weft-ab-stitched"},
    {"name": "graphaware", "ticket": "AB-graphaware-10ep", "data": f"{GRAPHAWARE_DIR}/train.jsonl",
     "gz": f"{GRAPHAWARE_DIR}/train.jsonl.gz", "model_dir": "models/weft-ab-graphaware"},
]


def log(msg):
    print(f"[weft-ab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    log(" ".join(str(c) for c in cmd))
    result = subprocess.run([str(c) for c in cmd], **kw)
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit {result.returncode}: {cmd}")
    return result


# 1. Environment probe. Known typo to avoid: device_count(), never get_device_count().
import platform
import torch  # noqa: E402
import transformers  # noqa: E402

log(platform.platform())
print(torch.__version__, torch.version.cuda, transformers.__version__)
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

# 2. Clone the branch (shallow; the gz train sets ride in git).
repo = f"{WORK}/versieve"
if not os.path.isdir(repo):
    run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, repo])
os.chdir(repo)
log(f"HEAD: {subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}")

# 3. Base encoder on Kaggle's pipe; the trainer never downloads itself.
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download(BASE_MODEL)
# The trainer's built-in evaluation runs the W1 harness static baseline,
# which fails closed without a local snapshot of its own model.
snapshot_download("minishlab/potion-base-32M")
log("base snapshot ready")

# 4. Decompress both train sets and pre-flight both under the trainer's load_pairs.
for arm in ARMS:
    if not os.path.isfile(arm["data"]):
        with gzip.open(arm["gz"], "rb") as src, open(arm["data"], "wb") as dst:
            shutil.copyfileobj(src, dst)
    run([sys.executable, "-c",
         f"import importlib.util; spec=importlib.util.spec_from_file_location('t','scripts/train-weft-specialist.py');"
         f"m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
         f"pairs=m.load_pairs(__import__('pathlib').Path('{arm['data']}')); print('{arm['name']}', len(pairs))"])
    log(f"{arm['name']} pre-flight ok")

# 5. Train both arms, stitched before graph-aware (the baseline exists if the
#    session dies). Same recipe both arms; only the pair compilation differs.
for arm in ARMS:
    run([sys.executable, "scripts/train-weft-specialist.py",
         "--device", "cuda", "--epochs", EPOCHS, "--seed", SEED, "--lr-base", "0",
         "--train-data", arm["data"], "--ticket", arm["ticket"],
         "--data-scale", "live-v5-fullscale",
         "--model-dir", arm["model_dir"],
         "--out", f"{WORK}/ledger-weft-ab-{arm['name']}.json"])
    log(f"arm {arm['name']} trained")

# 6. Gate evaluation per arm on the shared instruments (identical to the v5
#    release evaluation; thresholds are in-sample max-F1 sweeps, disclosed).
for arm in ARMS:
    run([sys.executable, "scripts/evaluate-weft-v5-gates.py",
         "--model-dir", arm["model_dir"],
         "--eval-jsonl", EVAL_JSONL, "--heldout-jsonl", HELDOUT_JSONL,
         "--out", f"{WORK}/gate-eval-ab-{arm['name']}.json"])
    log(f"arm {arm['name']} gates evaluated")

# 7. Mid-band negative mass diagnostic (reported, never gated): the share of
#    negatives scoring in [0.45, 0.55) per instrument, per arm.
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


diagnostic = {}
for arm in ARMS:
    eval_rows = [json.loads(line) for line in open(EVAL_JSONL, encoding="utf-8") if line.strip()]
    heldout_rows = [json.loads(line) for line in open(HELDOUT_JSONL, encoding="utf-8") if line.strip()]
    diagnostic[arm["name"]] = {"eval": midband(arm["model_dir"], eval_rows),
                              "heldout": midband(arm["model_dir"], heldout_rows)}
    log(f"arm {arm['name']} mid-band computed")
with open(f"{WORK}/midband-diagnostic.json", "w", encoding="utf-8") as fh:
    json.dump({"kind": "weft-ab-midband-diagnostic",
               "definition": "share of negatives with link score in [0.45, 0.55), per instrument, per arm; reported diagnostic, never gated",
               "arms": diagnostic}, fh, indent=2)
    fh.write("\n")

# 8. Copy the trained model dirs to the working output so the run is auditable.
for arm in ARMS:
    dst = f"{WORK}/weft-ab-{arm['name']}"
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(arm["model_dir"], dst)
log("done: outputs under /kaggle/working")
