# Kaggle runner for the Weft ring readiness wave (gegearsyah/versieve#101, steps 2 and 3).
# Re-ranker baselines stay on CPU as their scripts require. The answer bench runs on the
# GPU in float16 at three and five passages so both budgets come from one device.
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Inputs live wherever Kaggle mounted or unpacked them; unpack the upload only if it stayed zipped.
found = [q.parent for q in Path("/kaggle/input").rglob("D-tree") if q.is_dir()]
if found:
    INPUTS = found[0]
else:
    out = Path("/kaggle/working/inputs-unzipped")
    shutil.unpack_archive(next(Path("/kaggle/input").rglob("inputs.zip")), out)
    INPUTS = out if (out / "repo" / "scripts").is_dir() else out / "inputs"
assert (INPUTS / "repo" / "scripts").is_dir(), [str(q) for q in Path("/kaggle/input").rglob("*")][:30]
SRC = INPUTS.parent if (INPUTS.parent / "qwen-sha256.txt").is_file() else Path("/kaggle/input/datasets/gegeardiyansyah/weft-ring-readiness-inputs")
REPO = Path("/kaggle/working/repo")
LOG = Path("/kaggle/working/runner.log")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run(script: str, *args: str) -> int:
    out_dir = REPO / "results" / args[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, f"scripts/{script}", *args]
    log("start: " + " ".join(cmd))
    with (out_dir / "kaggle-run.log").open("a") as fh:
        code = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    log(f"end ({code}): {script}")
    return code


log(f"python {sys.version.split()[0]}")
shutil.copytree(INPUTS / "repo", REPO, dirs_exist_ok=True)
# The benches read Windows-style relative paths (D:/...); give them that tree under the repo.
(REPO / "D:").mkdir()
shutil.copytree(INPUTS / "D-tree", REPO / "D:", dirs_exist_ok=True)
shutil.copytree(INPUTS / "hf", REPO / "D:" / "weft-models" / "huggingface")
os.chdir(REPO)
os.environ["HF_HOME"] = str(REPO / "D:" / "weft-models" / "huggingface")  # the re-ranker script has no default

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q",
     "transformers==4.57.6", "tokenizers==0.22.2", "huggingface-hub==0.36.2",
     "sentence-transformers==5.3.0"],
    stdout=subprocess.DEVNULL,
)
import torch  # noqa: E402

log(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")

# Reader weights: public snapshot, pinned by revision and checked against the workstation hash.
from huggingface_hub import snapshot_download  # noqa: E402

want = (SRC / "qwen-sha256.txt").read_text().split()[0]
got_dir = snapshot_download(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    cache_dir=str(REPO / "D:" / "rtio-hf-cache" / "hub"),  # the bench expects <cache>/hub
)
got = sha256(Path(got_dir) / "model.safetensors")
assert got == want, f"reader sha256 {got} != {want}"
log("reader weights match the workstation copy")

ANSWER = "run-weft-musique-answer-bench.py"
answer_cmds = [
    (ANSWER, "--device", "cuda", "--question-limit", "40",
     "--out-dir", "results/weft-public-multihop-bench-gpu-smoke"),
    (ANSWER, "--device", "cuda", "--k", "3",
     "--out-dir", "results/weft-public-multihop-bench-gpu-k3"),
    (ANSWER, "--device", "cuda", "--k", "5",
     "--out-dir", "results/weft-public-multihop-bench-gpu-k5"),
]


def answer_chain() -> int:
    for i, cmd in enumerate(answer_cmds):
        if run(*cmd) != 0:
            return 1
        if i == 0:  # the smoke run only proves the device; it is not a result
            shutil.rmtree(REPO / "results" / cmd[-1])
    return 0


failed = answer_chain()
log("answer runs complete" if failed == 0 else "an answer run failed")

shutil.rmtree(REPO / "D:" / "rtio-hf-cache", ignore_errors=True)
shutil.rmtree(REPO / "D:", ignore_errors=True)
