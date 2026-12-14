"""Paired pronunciation eval on Modal, one H100: base Ministral 3 8B vs the v2.3 LoRA on the held-out names.

Runs eval/run_eval.py twice in the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), base and
then base + adapter, on the same seeded sample of the held-out file (600 rows, seed 0, balanced over kind and source;
the tag-free v2 prompt, greedy, max 300 tokens), then eval/paired_eval.py on the two prediction files. It prints
both models' metrics, the paired tuned - base difference of each metric with its 95% bootstrap CI and better /
worse / tied rows, and each side's failure rate (unparsed and empty replies), and exits non-zero when more than 2%
of either side's replies fail to parse.

Needs a Modal account only once the adapter and the held-out file are public on the Hub (no HF token): the base
model is public, and the scoring code comes from the checkout. Weights are cached on the Volume `halo-pron`
(created if missing). Outputs (base.jsonl, tuned.jsonl, base.json, tuned.json, paired.json, report.txt) go to
--out-dir.

From the repository root:
  # adapter and held-out file on the halo-pron Volume (paths from the Volume root), the defaults:
  modal run experiments/ben-pronunciation/configs/modal_eval.py
  # adapter from the Hub, held-out file from a Hub dataset repo:
  modal run experiments/ben-pronunciation/configs/modal_eval.py --adapter <hub repo id> \
      --eval-dataset <hub dataset repo id> --eval-file test.jsonl
  modal run experiments/ben-pronunciation/configs/modal_eval.py --n 60      # quick check on 60 rows
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

# Modal keeps its runtime apart from the image's Python packages on Image Builder 2025.06+ (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

EXP_DIR = Path(__file__).resolve().parents[1]
# The container mirrors the experiment's layout: eval/run_eval.py imports check/ from its parent directory.
REMOTE_EXP = "/root/pron"
REMOTE_OUT = "/tmp/pron-eval"
VOLUME_MOUNT = "/mnt/pron"
BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
V23_ADAPTER = "/checkpoints/ministral3-8b-pron-v23/checkpoint-1704"
HELDOUT_FILE = "/heldout-v2/test.jsonl"

app = modal.App("halo-pron-eval")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        # The vLLM image ships python3 but no bare `python`, which Modal needs to detect the interpreter.
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"uv pip install --system --no-cache 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{VOLUME_MOUNT}/hf"})
    .add_local_dir(
        str(EXP_DIR / "eval"), f"{REMOTE_EXP}/eval", ignore=["**/__pycache__", "results", "test_*.py", "*.md"]
    )
)
for _module in ("answers.py", "ipa_metrics.py", "prepare.py"):
    image = image.add_local_file(str(EXP_DIR / "check" / _module), f"{REMOTE_EXP}/check/{_module}")
volume = modal.Volume.from_name("halo-pron", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", cpu=8.0, volumes={VOLUME_MOUNT: volume}, timeout=60 * 60)
def paired_pron_eval(
    eval_file: str, eval_dataset: str, adapter: str, n: int, seed: int, max_failure_rate: float
) -> dict:
    """Base and tuned run_eval.py passes, then paired_eval.py; return the exit code and output files."""
    sys.path.insert(0, f"{REMOTE_EXP}/eval")
    from run_eval import render  # noqa: PLC0415 - in the image only, under REMOTE_EXP

    if eval_dataset:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - in the image only

        eval_path = hf_hub_download(eval_dataset, eval_file, repo_type="dataset")
    else:
        eval_path = f"{VOLUME_MOUNT}{eval_file}"
    lora = f"{VOLUME_MOUNT}{adapter}" if adapter.startswith("/") else adapter
    out = Path(REMOTE_OUT)
    out.mkdir(parents=True, exist_ok=True)
    common = [sys.executable, "eval/run_eval.py", "--eval-file", eval_path, "--n", str(n), "--seed", str(seed)]
    common += ["--model", BASE_MODEL_ID]
    returncode = 0
    report = []
    for side, label, extra in (
        ("base", BASE_MODEL_ID, []),
        ("tuned", f"{BASE_MODEL_ID} + {adapter}", ["--lora", lora]),
    ):
        cmd = [*common, *extra, "--out", str(out / f"{side}.jsonl"), "--summary", str(out / f"{side}.json")]
        print("Running:", " ".join(cmd), flush=True)  # noqa: T201
        returncode = subprocess.run(cmd, cwd=REMOTE_EXP).returncode
        if returncode:
            break
        summary = json.loads((out / f"{side}.json").read_text(encoding="utf-8"))
        report.append(render(summary, f"{side}: {label} on {eval_file}, seed {seed}"))
    volume.commit()  # keep downloaded weights for the next run
    if not returncode:
        res = subprocess.run(
            [
                sys.executable,
                "eval/paired_eval.py",
                "--base",
                str(out / "base.jsonl"),
                "--tuned",
                str(out / "tuned.jsonl"),
                "--summary",
                str(out / "paired.json"),
                "--max-failure-rate",
                str(max_failure_rate),
            ],
            cwd=REMOTE_EXP,
            capture_output=True,
            text=True,
        )
        report.append(res.stdout + res.stderr)
        returncode = res.returncode
    (out / "report.txt").write_text("\n\n".join(report), encoding="utf-8")
    files = {p.name: p.read_text(encoding="utf-8") for p in out.glob("*")}
    return {"returncode": returncode, "files": files}


@app.local_entrypoint()
def main(
    adapter: str = V23_ADAPTER,
    eval_file: str = HELDOUT_FILE,
    eval_dataset: str = "",
    n: int = 600,
    seed: int = 0,
    max_failure_rate: float = 0.02,
    out_dir: str = "/tmp/halo-pron-eval",
) -> None:
    """adapter: HF repo id, or a path on the halo-pron Volume starting with /.
    eval_file: a path on the halo-pron Volume starting with /, or a file in the --eval-dataset Hub repo."""
    if not eval_dataset and not eval_file.startswith("/"):
        raise SystemExit("--eval-file must be a Volume path starting with / unless --eval-dataset is given")
    result = paired_pron_eval.remote(eval_file, eval_dataset, adapter, n, seed, max_failure_rate)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in result["files"].items():
        (dest / name).write_text(text, encoding="utf-8")
    print(result["files"].get("report.txt", "no report.txt was written"))  # noqa: T201
    print(f"outputs: {dest}")  # noqa: T201
    if result["returncode"]:
        raise SystemExit(f"modal_eval.py: a step exited {result['returncode']}")
