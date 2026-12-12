# Kaggle fallback for Weft benchmarks

Written 2026-12-12. The founder approved moving benchmark runs to Kaggle when the
workstation is needed for other research or kills runs for low memory.

## What is on Kaggle (account `gegeardiyansyah`, both private)

| Item | Reference | Holds |
|---|---|---|
| Dataset | `gegeardiyansyah/weft-ring-readiness-inputs` | `inputs.zip` with `inputs/inputs/repo/scripts` (bench scripts), `inputs/inputs/repo/results` (Stack Exchange SQA and eval questions), `inputs/inputs/D-tree/weft-v2-corpora` (MuSiQue dev file and counterpart folder, MiniLM caches, Ubuntu IRC test split), `inputs/inputs/hf` (MiniLM and MS MARCO cross-encoder caches); plus `qwen-sha256.txt`, the expected SHA-256 of the reader weights |
| Notebook | `gegeardiyansyah/weft-ring-readiness-wave` | The runner, the same code as `scripts/run-weft-kaggle-answer-runner.py` |

The local staging folder (`D:/weft-kaggle-bundle`, about 644 MB of uploads and
downloaded outputs) is no longer needed and can be deleted. The dataset and the
notebook stay.

## How to use it

There is no `kaggle` binary on PATH. Use the CLI through `uvx`:

```
uvx --with six kaggle datasets files gegeardiyansyah/weft-ring-readiness-inputs --page-size 200
uvx --with six kaggle datasets version -p <staging folder> --dir-mode zip -m "<change note>"
uvx --with six kaggle kernels push -p <folder holding kernel.py and kernel-metadata.json>
uvx --with six kaggle kernels status gegeardiyansyah/weft-ring-readiness-wave
uvx --with six kaggle kernels output gegeardiyansyah/weft-ring-readiness-wave -p <download folder>
uvx --with six kaggle kernels pull gegeardiyansyah/weft-ring-readiness-wave -p <folder>
```

- Always pass `--dir-mode zip` when updating the dataset. Without it the folder contents
  are dropped and the dataset is emptied. The file listing and the status lag a few
  minutes behind an upload.
- To rebuild the staging folder, recreate the layout in the table above inside a
  folder named `inputs` and add a `dataset-metadata.json` with the dataset `id`.
- The notebook needs GPU and internet enabled (the reader is downloaded once and its
  hash checked). Each push is a new notebook version.
- Kaggle gives 30 GPU hours a week. The three- and five-passage answer runs took about
  36 and 44 minutes.

## What the runner does

1. Finds the inputs under `/kaggle/input`, unzipping `inputs.zip` only if Kaggle left it zipped.
2. Copies the repo scripts and the data under `/kaggle/working/repo`, placing the data in a directory literally named `D:` so that the scripts' `D:/...` relative paths resolve on Linux.
3. Installs pinned package versions and downloads `Qwen/Qwen2.5-1.5B-Instruct` at a pinned revision, asserting the safetensors hash.
4. Runs `scripts/run-weft-musique-answer-bench.py` with `--device cuda`: a 40-question smoke run (deleted afterwards), then `--k 3`, then `--k 5`, each into its own `results/weft-public-multihop-bench-gpu-*` folder.

Known limit: the runner writes each run's log into `results/results/<out-dir>/kaggle-run.log` (a doubled `results` folder, because the output folder argument already contains `results/`). The logs are not results and are not committed.

## Trap when a script imports the open-pool bench

`scripts/run-weft-openpool-ringwalk-bench.py` sets `CUDA_VISIBLE_DEVICES=-1` at import and calls `torch.cuda.is_available()`. Called with the GPUs hidden, torch keeps answering "no GPU" for the rest of the process, and a later `.to("cuda")` fails with "No CUDA GPUs are available". Restoring the environment variable does not help. The answer bench answers that query itself through its `refuse_gpu` helper; any new GPU script that imports the open-pool bench must do the same.

## State of the answer bench on the workstation

`scripts/run-weft-musique-answer-bench.py --device cuda` crashes at the reader load on the workstation (segmentation fault, cause not found as of 2026-12-12). It ran to completion on Kaggle. The CPU default path ran there and on the workstation earlier.
