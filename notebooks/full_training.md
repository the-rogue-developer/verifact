# Run the FEVER training matrix

## Start with the smoke profile

In Kaggle cell K1 or Colab cell C1, set `PROFILE = "smoke"` and keep
`THROUGH_SEED = 42`. Run the platform cells and Shared cells 1–4 in order.
The smoke profile samples up to 5,000 eligible FEVER training rows, runs
Stage 1 for 300 optimizer steps and each continuation for 100 steps, and
uses at most 500 examples per evaluation split. Smaller splits keep all
their examples. Budget under 20 minutes on a ready T4 if setup and storage
transfers are fast.

The first pass pauses after saving `checkpoint-150`. Wait for
`Smoke checkpoint 150 saved. Rerun to resume.` before stopping the notebook.
For Kaggle rolling backups, this message appears after the upload command
succeeds. End the session to test an actual restore. Restart with the same
commit and settings, set `CREATE_BACKUP = False` on Kaggle, and rerun the
cells. The log should say `Resuming from checkpoint-150`. When Stage 1 and
both continuations finish, run Shared cell 5 to see the smoke report.

Smoke uses the same backup and restore code as the full profile. It adds
`-smoke` to the state and scratch directory names and to the Kaggle
dataset slug. Leave the base names in K1 or C1 unchanged. This keeps its
checkpoint, MLflow store, and report separate from real results. After the
smoke run, switch `PROFILE` back to `"full"` and create its separate Kaggle
backup if needed.

The matrix runs seed 42, then 13, then 2026. For each seed it trains Stage 1,
Hindi, and English control before evaluating all three. Start one runtime per
state directory. The full profile uses two epochs on every eligible FEVER
training row. Use `--profile fallback-100k` with a separate state directory
if the full run is not feasible.

The logged T4 pace (20,000 rows in 391.8 seconds) gives roughly **74 minutes
per full epoch**, or **7 hours 27 minutes** for three two-epoch Stage 1 runs.
The earlier 5,401-row, two-epoch continuation took 255.7 seconds, or about
**26 minutes** for six similar continuations. Each evaluation scores about
15,000 claim–evidence pairs once per model and derives both X-Fact modes
from those predictions. At the logged 112–185 examples/second, budget
**12–20 minutes** for nine models. The full matrix is approximately
**8 h 05 min–8 h 15 min** before Drive or Kaggle writes, setup, and recovery.
The 100K fallback takes approximately **3 h 55 min–4 h 05 min** on the same
basis. Measure the first 1,000 steps to refine the estimate for your runtime.
[Timing logs](colab_experiments.ipynb)

You need the three translated Hindi JSONL splits, retaining their
`orig_claim` or original FEVER row IDs. The old mixed Hindi training file
can be used if its English rehearsal rows match the FEVER train version.
The first run downloads English FEVER and X-Fact evaluation data and pins
their source revisions. The supplied Hindi split and FEVER exclusions stay
fixed for all seeds. Never attach X-Fact to a training input.

## Kaggle cells

Choose a T4 GPU and enable Internet. Attach a private input dataset containing
`train.jsonl`, `dev.jsonl`, and `translated_test.jsonl` for Hindi. Use the
copy-path action in Kaggle to find its mount point.

Kaggle's T4 machine has two GPUs. K1 makes only one visible. With both, the
Trainer wraps the model in `nn.DataParallel`, and the first smoke run measured
1.9 s per 64-example step (34 examples/s), slower per example than one T4
(0.54 s per 32-example step, 59 examples/s, in the logged Colab run).

### K1. Paths and checkpoint persistence

```python
from pathlib import Path
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4; set before torch initialises CUDA

REPO = Path("/kaggle/working/verifact")
BASE_STATE = Path("/kaggle/working/verifact-full-training")
BASE_SCRATCH = Path("/kaggle/temp/verifact-full-training")
BASE_SCRATCH.parent.mkdir(parents=True, exist_ok=True)
INPUT_CACHE = Path("/kaggle/temp/verifact-prepared")
HINDI = Path("/kaggle/input/YOUR-HINDI-DATASET")
BASE_STATE_DATASET = "YOUR_KAGGLE_USERNAME/verifact-rolling-state"
CREATE_BACKUP = True  # True once for a new dedicated dataset, then False
NOTEBOOK_OUTPUT = None  # Or exact directory of an attached prior matrix output
BUDGET_GIB = None
REF = "feature/full-training"  # Use the printed commit SHA on later sessions
PROFILE = "full"
THROUGH_SEED = 42  # After 42 completes, use 13, then 2026
```

### K2. Install and authenticate

```python
%pip install -q kaggle
from kaggle_secrets import UserSecretsClient
import os

secrets = UserSecretsClient()
os.environ["KAGGLE_USERNAME"] = secrets.get_secret("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = secrets.get_secret("KAGGLE_KEY")
```

Use Kaggle notebook secrets for the legacy API credentials. The dedicated
state dataset is private. It is a rolling backup, so the uploader removes
older versions and retains the latest and previous completed checkpoint
inside the current backup. Use a dataset created solely for this run.
To use saved notebook outputs instead, set `BASE_STATE_DATASET = None` and supply
`NOTEBOOK_OUTPUT` when restoring. That mode can recover only the checkpoint
present in an output you successfully saved. [Kaggle dataset CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md#kaggle-datasets-version)

Next run **Shared cells 1–5**.

## Colab cells

Choose a T4 GPU runtime.

### C1. Mount Drive and set paths

```python
from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/verifact")
REPO = Path("/content/verifact")
BASE_STATE = DRIVE / "full-training"
BASE_SCRATCH = Path("/content/verifact-training-scratch")
INPUT_CACHE = DRIVE / "prepared-full-training"
HINDI = DRIVE / "hindi"
BASE_STATE_DATASET = None
CREATE_BACKUP = False
NOTEBOOK_OUTPUT = None
BUDGET_GIB = None  # If needed, cap this matrix directory to what your Drive quota can hold
REF = "feature/full-training"  # Use the printed commit SHA on later sessions
PROFILE = "full"
THROUGH_SEED = 42  # After 42 completes, use 13, then 2026
```

Place `train.jsonl`, `dev.jsonl`, and `translated_test.jsonl` under
`HINDI`, or override the corresponding paths in Shared cell 4. On Drive,
allow space for two full checkpoints of the active job plus the completed
FP16 models. Set `BUDGET_GIB` to the total quota available to the matrix
directory if the mounted filesystem reports more space than your actual
quota. The runner prints both measured usage and estimated required space.

Next run **Shared cells 1–5**.

## Shared cells

### 1. Checkout, dependencies, and GPU check

```python
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)

if not REPO.exists():
    run("git", "clone", "https://github.com/the-rogue-developer/verifact.git", REPO)
run("git", "fetch", "origin", REF, cwd=REPO)
run("git", "checkout", "--detach", "FETCH_HEAD", cwd=REPO)
os.chdir(REPO)
run("git", "rev-parse", "HEAD")
run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "-r", "requirements-tracking.txt")
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import torch
assert torch.cuda.is_available(), "Select a GPU runtime before launching the matrix"
print(torch.cuda.get_device_name(0))
```

### 2. Restore state or create a dedicated private Kaggle backup

```python
sys.path.insert(0, str(REPO / "src"))
from verifact.experiments.checkpoints import matrix_locations
from verifact.experiments.kaggle_storage import restore_storage

STATE, SCRATCH, STATE_DATASET = matrix_locations(BASE_STATE, BASE_SCRATCH, BASE_STATE_DATASET, PROFILE)
if NOTEBOOK_OUTPUT is not None:
    restore_storage(STATE, Path(NOTEBOOK_OUTPUT), profile=PROFILE)
elif STATE_DATASET and not CREATE_BACKUP and not (STATE.exists() and any(STATE.iterdir())):
    with TemporaryDirectory(dir="/kaggle/temp") as download:
        run("kaggle", "datasets", "download", "-d", STATE_DATASET, "-p", download, "--unzip")
        restore_storage(STATE, Path(download), profile=PROFILE)
elif STATE_DATASET and CREATE_BACKUP:
    with TemporaryDirectory(dir="/kaggle/temp") as upload:
        seed_dir = Path(upload)
        (seed_dir / "dataset-metadata.json").write_text(
            json.dumps({"id": STATE_DATASET, "title": "VeriFact private rolling state"}), encoding="utf-8"
        )
        (seed_dir / "README.txt").write_text("Private rolling matrix backup.\n", encoding="utf-8")
        run("kaggle", "datasets", "create", "-p", seed_dir, "--keep-tabular")
        CREATE_BACKUP = False
```

### 3. Prepare pinned FEVER and X-Fact inputs

```python
from huggingface_hub import HfApi

STATE.mkdir(parents=True, exist_ok=True)
INPUT_CACHE.mkdir(parents=True, exist_ok=True)
lock = STATE / "dataset-revisions.json"
xfact_url = "https://github.com/utahnlp/x-fact.git"
if lock.exists():
    revisions = json.loads(lock.read_text(encoding="utf-8"))
else:
    revisions = {
        "fever": HfApi().dataset_info("copenlu/fever_gold_evidence").sha,
        "xfact": subprocess.check_output(["git", "ls-remote", xfact_url, "HEAD"], text=True).split()[0],
    }
    lock.write_text(json.dumps(revisions, indent=2), encoding="utf-8")
print(revisions)

FEVER = INPUT_CACHE / "fever" / revisions["fever"]
if not all((FEVER / filename).is_file() for filename in ("train.jsonl", "dev.jsonl")):
    run(sys.executable, "scripts/prepare_data.py", "fever", "--hf-revision", revisions["fever"], "--out-dir", FEVER)
xfact_repo = INPUT_CACHE / "x-fact"
if not xfact_repo.exists():
    run("git", "clone", xfact_url, xfact_repo)
run("git", "checkout", "--detach", revisions["xfact"], cwd=xfact_repo)
XFACT = xfact_repo / "data" / "x-fact"
```

### 4. Preflight, then train or resume

```python
overrides = [
    f"matrix.root={BASE_STATE}", f"matrix.scratch={BASE_SCRATCH}",
    f"matrix.inputs.fever_train={FEVER / 'train.jsonl'}",
    f"matrix.inputs.fever_dev={FEVER / 'dev.jsonl'}",
    f"matrix.inputs.hindi_train={HINDI / 'train.jsonl'}",
    f"matrix.inputs.hindi_dev={HINDI / 'dev.jsonl'}",
    f"matrix.inputs.hindi_test={HINDI / 'translated_test.jsonl'}",
    f"matrix.inputs.xfact_test={XFACT / 'test.all.tsv'}",
    f"matrix.inputs.xfact_ood={XFACT / 'ood.tsv'}",
]
if BUDGET_GIB is not None:
    overrides.append(f"matrix.storage_budget_gib={BUDGET_GIB}")
if BASE_STATE_DATASET:
    overrides.append(f"matrix.kaggle_backup_dataset={BASE_STATE_DATASET}")
cmd = [sys.executable, "scripts/run_training_matrix.py", "--profile", PROFILE, "--through-seed", THROUGH_SEED]
run(*cmd, "--preflight", "--set", *overrides)
run(*cmd, "--set", *overrides)
```

Repeat from the platform cells after a disconnect, reusing the same commit,
paths, dependencies, profile, and seed target. Increase `THROUGH_SEED` after
each successful seed. A restored training attempt reuses verified checkpoint
state and logs its resume position in the same MLflow experiment. Checkpoints
contain trusted Trainer state, including optimizer state. Restore only a
snapshot created by your own run. Completed training and evaluation are skipped
only after validating their receipts.

### 5. Read the partial or final report

```python
from IPython.display import Markdown, display
display(Markdown((STATE / PROFILE / "RESULTS.md").read_text(encoding="utf-8")))
```

The report updates after each complete seed and includes paired Hindi-minus-
control effects. The machine-readable metrics and split provenance are in
`summary.json`. MLflow uses `STATE/mlruns`; on a machine with the restored
directory, set `MLFLOW_ALLOW_FILE_STORE=true` and launch
`mlflow ui --backend-store-uri PATH_TO_MLRUNS`. Add the final table to the
repository's `RESULTS.md` after all three seeds finish. Keep checkpoints,
dataset files, and authentication material outside Git.
