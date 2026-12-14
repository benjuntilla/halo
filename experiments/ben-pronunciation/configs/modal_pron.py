"""Modal runner for the pronunciation SFT: Halo 1.3.0 LoRA SFT of Ministral 3 8B, then vLLM predictions on the check set.

Images and credentials follow experiments/ben-cpt-poker/configs/modal_halo.py and human-docs/modal.md. Data,
checkpoints and the Hub cache live on the Modal Volume `halo-pron` (v2), mounted at /mnt/pron. Run from
experiments/ben-pronunciation/ through varlock, which supplies MODAL_TOKEN_*, HF_TOKEN and WANDB_API_KEY:

  # SFT rows (data/make_sft.py) onto the Volume
  varlock run --path ../ben-cpt-poker -- modal volume create halo-pron --version=2
  varlock run --path ../ben-cpt-poker -- modal volume put -f halo-pron /home/ben/halo-logs/pron/sft /sft

  # 20-step smoke test, then the run (W&B when --run-name is given and WANDB_API_KEY is set)
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::train_sft --max-steps 20 \
      --output-vol-dir /mnt/pron/checkpoints/smoke --run-name pron-v1-smoke
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::train_sft --run-name pron-v1-smn-e2

  # v1.1: pronunciation rows plus 25% UltraChat rows (data/make_mixed.py), held-out files under /heldout; check the
  # trained spans through Halo's own row map and collator; train with the longer rows flattened per batch
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::mixed
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::labels \
      --dataset-vol-path /mnt/pron/sft-mixed/train.jsonl --indices 0,3 --max-length 2048 --padding-free
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::train_sft \
      --dataset-vol-path /mnt/pron/sft-mixed/train.jsonl --max-length 2048 --padding-free \
      --output-vol-dir /mnt/pron/checkpoints/ministral3-8b-pron-mix-r64 --run-name pron-v1.1-mix-r64-lr1e-4-e2

  # Greedy predictions of base (no --lora-vol-path) or base + LoRA, tagged and untagged; then check/score.py
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::predict \
      --lora-vol-path /mnt/pron/checkpoints/ministral3-8b-pron-lora --out /home/ben/halo-logs/pron/pred_x.jsonl

  # v2 (README "Training v2"): held-out files under /heldout-v2, rows from data/make_sft.py under /sft-v2; mix,
  # train one epoch with a mid-run checkpoint, then score a seeded sample of test.jsonl with eval/run_eval.py
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::mixed \
      --pron-vol-path /mnt/pron/sft-v2/train.jsonl --out-vol-path /mnt/pron/sft-v2-mixed/train.jsonl \
      --exclude-vol-paths /mnt/pron/heldout-v2/check_set.jsonl,/mnt/pron/heldout-v2/test.jsonl,/mnt/pron/heldout-v2/fresh_pool.jsonl
  varlock run --path ../ben-cpt-poker -- modal run --detach configs/modal_pron.py::train_sft \
      --dataset-vol-path /mnt/pron/sft-v2-mixed/train.jsonl --max-length 2048 --padding-free --num-train-epochs 1 \
      --save-steps 1895 --output-vol-dir /mnt/pron/checkpoints/ministral3-8b-pron-v2-wiki-mix-r64 \
      --run-name pron-v2-wiki-mix-r64
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::heldout_eval --tag v2-ck3789 \
      --lora-vol-path /mnt/pron/checkpoints/ministral3-8b-pron-v2-wiki-mix-r64/checkpoint-3789

  # Any train_sft run with this run's Modal timeout set (hours, at most 24; train_sft's own is 24); --resume
  # continues the newest complete checkpoint of an interrupted run in --output-vol-dir (read train_sft's docstring)
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::train_sft_timed --timeout-hours 6 \
      --dataset-vol-path /mnt/pron/sft-v2-mixed/train.jsonl --max-length 2048 --padding-free --resume \
      --output-vol-dir /mnt/pron/checkpoints/<interrupted run> --run-name <its run name>

  # General-capability guard: base vs base + LoRA on ben-cpt-poker/eval/general_guard.py's 750 items
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::general_guard \
      --lora-vol-path /mnt/pron/checkpoints/ministral3-8b-pron-lora/checkpoint-1532 --tag v1-e2
  # Several adapters against one base pass (defaults: v1.1 (a) and v2.3), then adapter against adapter
  varlock run --path ../ben-cpt-poker -- modal run configs/modal_pron.py::general_guard_shared_base

Every training, data and eval function ends its log with `RUN-END status=<ok|failed> rc=<n> step=<n|unknown>` and
raises on a non-zero exit, so the app shows failed; a log without that line ended some other way (timeout,
preemption, a lost client). experiments/report-tools/job_status.py reads it, with the app state and the last step.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import modal

# Modal keeps its runtime apart from Halo's Python packages on Image Builder 2025.06+ (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

CONFIG_DIR = Path(__file__).resolve().parent
CONFIG_NAME = "ministral3-8b-pron-lora.yaml"
BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_MODEL_NAME = "pron"
app = modal.App("halo-pron-sft")

trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/pron/hf",
            "HF_DATASETS_CACHE": "/mnt/pron/hf/datasets",
            "TMPDIR": "/mnt/pron/tmp",
            "HALO_DATA_ROOT": "/mnt/pron",
        }
    )
    .add_local_file(str(CONFIG_DIR / CONFIG_NAME), remote_path=f"/configs/{CONFIG_NAME}")
)

vllm_base_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        # The vLLM image ships python3 but no bare `python`, which Modal needs to detect the interpreter.
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"uv pip install --system --no-cache 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/pron/hf", "TMPDIR": "/mnt/pron/tmp"})
)
vllm_image = vllm_base_image.add_local_file(
    str(CONFIG_DIR.parent / "check" / "answers.py"), remote_path="/root/answers.py"
)
# eval/run_eval.py with the check/ modules it imports, in the same relative layout.
run_eval_image = vllm_base_image.add_local_file(
    str(CONFIG_DIR.parent / "eval" / "run_eval.py"), remote_path="/root/pron/eval/run_eval.py"
)
for _module in ("answers.py", "ipa_metrics.py", "prepare.py"):
    run_eval_image = run_eval_image.add_local_file(
        str(CONFIG_DIR.parent / "check" / _module), remote_path=f"/root/pron/check/{_module}"
    )
# The poker project's general-capability guard (items, scoring, statistics); it reads GSM8K and MMLU with pyarrow.
GENERAL_GUARD = CONFIG_DIR.parent.parent / "ben-cpt-poker" / "eval" / "general_guard.py"
general_guard_image = vllm_base_image.run_commands(
    "python3 -c 'import pyarrow' 2>/dev/null || uv pip install --system --no-cache 'pyarrow==20.0.0' "
    "|| python3 -m pip install --no-cache-dir 'pyarrow==20.0.0'"
).add_local_file(str(GENERAL_GUARD), remote_path="/root/general_guard.py")

volume = modal.Volume.from_name("halo-pron", create_if_missing=True, version=2)
# Modal's longest function timeout (https://modal.com/docs/guide/timeouts), train_sft's default. A 2-epoch run on
# v2.2-size data (~8.4 k steps at 1.76 s/it, ~4.1 h) would not fit the old 4 h.
MAX_TIMEOUT_HOURS = 24


def _checkpoint_steps(output_dir: str) -> list[int]:
    """Steps of the checkpoint-N directories in output_dir that hold a trainer_state.json (complete saves)."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted(
        int(d.name.split("-", 1)[1])
        for d in root.glob("checkpoint-*")
        if d.name.split("-", 1)[1].isdigit() and (d / "trainer_state.json").is_file()
    )


def _finish_run(returncode: int, step: int | None = None) -> int:
    """Commit the Volume, print the RUN-END line, and raise on a non-zero exit so the Modal app shows failed
    instead of "App completed". step is the newest saved checkpoint for training, else unknown."""
    volume.commit()
    status = "ok" if returncode == 0 else "failed"
    print(f"RUN-END status={status} rc={returncode} step={'unknown' if step is None else step}", flush=True)
    if returncode:
        raise RuntimeError(f"run failed with exit code {returncode}")
    return returncode


def _hf_token() -> str:
    """HF_TOKEN from the env (varlock, or the container's secret), else the token `hf auth login` saved."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token"))
    if token_path.is_file():
        return token_path.read_text(encoding="utf-8").strip()
    raise RuntimeError("No HuggingFace token: set HF_TOKEN through varlock or run `hf auth login`.")


# Forwarded from this machine at launch; nothing is stored in Modal.
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _hf_token()})
WANDB_SECRET = modal.Secret.from_dict(
    {
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", ""),
        "WANDB_ENTITY": "benjuntilla-arizona-state-university",
        "WANDB_PROJECT": "halo-pronunciation",
    }
)


def _write_run_config(dataset_path: str, report_to: str) -> str:
    """Copy the config with `dataset` and `report_to` set: Halo refuses `--dataset` on the CLI, and `report_to`
    takes only `none` there."""
    text = Path(f"/configs/{CONFIG_NAME}").read_text(encoding="utf-8")
    text, n_dataset = re.subn(r"(?m)^dataset:\n(?:  - .*\n)+", f"dataset:\n  - {dataset_path}\n", text)
    text, n_report = re.subn(r"(?m)^report_to: .*$", f"report_to: {report_to}", text)
    if (n_dataset, n_report) != (1, 1):
        raise RuntimeError(f"{CONFIG_NAME}: expected one `dataset:` block and one `report_to:` line")
    out = Path("/tmp") / CONFIG_NAME
    out.write_text(text, encoding="utf-8")
    return str(out)


@app.function(
    image=trainer_image,
    gpu="H100",
    volumes={"/mnt/pron": volume},
    secrets=[HF_SECRET, WANDB_SECRET],
    timeout=MAX_TIMEOUT_HOURS * 3600,
)
def train_sft(
    dataset_vol_path: str = "/mnt/pron/sft/train.jsonl",
    output_vol_dir: str = "/mnt/pron/checkpoints/ministral3-8b-pron-lora",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-4,
    seed: int = 42,
    run_name: str = "",
    lora_r: int = 0,
    lora_alpha: int = 0,
    max_length: int = 0,
    padding_free: bool = False,
    save_steps: int = 0,
    resume: bool = False,
) -> int:
    """Halo 1.3.0 LoRA SFT on one H100; logs to W&B when run_name is set and a key was forwarded. lora_r, lora_alpha
    and max_length override the config when non-zero; padding_free flattens each batch for the varlen kernel;
    save_steps > 0 saves every save_steps steps and at the end instead of the config's cadence.

    resume passes --resume_from_checkpoint=true: Halo continues the newest complete checkpoint-N in output_vol_dir
    (and starts fresh, with a warning, when there is none). Off by default, so a rerun into a used folder is
    refused rather than silently continued; that also makes a Modal restart after preemption fail loudly instead
    of training from step 0 again. With the config's save_only_model: false a resume is exact.

    Cadence is fixed at the first launch. On a resume the HF Trainer reloads trainer_state.json from the
    checkpoint, and its eval_steps, save_steps and logging_steps win over the config and any CLI value (save_steps
    here included); set cadence before the first step.

    The config's save_total_limit: 2 deletes all but the two newest checkpoints at every save, resumed runs
    included. Copy a checkpoint you evaluated to its own path first, and never resume into a run directory whose
    older checkpoints are still needed."""
    use_wandb = bool(run_name and os.environ.get("WANDB_API_KEY"))
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/pron") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/sft.py",
        _write_run_config(dataset_vol_path, report_to="wandb" if use_wandb else "none"),
        f"--output_dir={output_vol_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        f"--seed={seed}",
    ]
    overrides = {"lora_r": lora_r, "lora_alpha": lora_alpha, "max_length": max_length}
    cmd += [f"--{key}={value}" for key, value in overrides.items() if value]
    if padding_free:
        cmd.append("--padding_free=true")
    if save_steps > 0:
        cmd += ["--save_strategy=steps", f"--save_steps={save_steps}"]
    if use_wandb:
        cmd.append(f"--run_name={run_name}")
    if max_steps > 0:
        # Smoke test: log every step, skip eval, save the adapter at the last step.
        cmd += [
            f"--max_steps={max_steps}",
            "--logging_steps=1",
            "--eval_strategy=no",
            "--save_strategy=steps",
            f"--save_steps={max_steps}",
        ]
    if resume:
        cmd.append("--resume_from_checkpoint=true")

    had_checkpoints = bool(_checkpoint_steps(output_vol_dir))
    print("Running:", " ".join(cmd), flush=True)
    returncode = subprocess.run(cmd, check=False).returncode
    if returncode and had_checkpoints and not resume:
        print(
            f"HINT: {output_vol_dir} already held checkpoints before this run, and Halo refuses a non-empty "
            "output_dir without a resume (this is also what a preempted, restarted run hits). Pass --resume to "
            "continue its newest complete checkpoint, or pass a new --output-vol-dir.",
            flush=True,
        )
    steps = _checkpoint_steps(output_vol_dir)
    return _finish_run(returncode, steps[-1] if steps else None)


@app.local_entrypoint()
def train_sft_timed(
    timeout_hours: float = MAX_TIMEOUT_HOURS,
    dataset_vol_path: str = "/mnt/pron/sft/train.jsonl",
    output_vol_dir: str = "/mnt/pron/checkpoints/ministral3-8b-pron-lora",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-4,
    seed: int = 42,
    run_name: str = "",
    lora_r: int = 0,
    lora_alpha: int = 0,
    max_length: int = 0,
    padding_free: bool = False,
    save_steps: int = 0,
    resume: bool = False,
) -> None:
    """train_sft with this run's Modal timeout set to timeout_hours (at most Modal's 24)."""
    if not 0 < timeout_hours <= MAX_TIMEOUT_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_TIMEOUT_HOURS}]")
    train_sft.with_options(timeout=int(timeout_hours * 3600)).remote(
        dataset_vol_path=dataset_vol_path,
        output_vol_dir=output_vol_dir,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        seed=seed,
        run_name=run_name,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_length=max_length,
        padding_free=padding_free,
        save_steps=save_steps,
        resume=resume,
    )


@app.function(
    image=trainer_image.add_local_file(
        str(CONFIG_DIR.parent / "data" / "make_mixed.py"), remote_path="/root/pron/data/make_mixed.py"
    ).add_local_file(
        str(CONFIG_DIR.parent / "eval" / "contamination.py"), remote_path="/root/pron/eval/contamination.py"
    ),
    volumes={"/mnt/pron": volume},
    secrets=[HF_SECRET],
    timeout=60 * 60,
)
def build_mixed(
    pron_vol_path: str,
    exclude_vol_paths: list[str],
    out_vol_path: str,
    max_tokens: int,
    general_share: float,
    math_share: float,
) -> int:
    """data/make_mixed.py in the Halo image, reading and writing the Volume."""
    for subdir in ("hf/datasets", "tmp"):
        (Path("/mnt/pron") / subdir).mkdir(parents=True, exist_ok=True)
    cmd = ["python", "/root/pron/data/make_mixed.py", "--pron", pron_vol_path, "--out", out_vol_path]
    cmd += ["--general-share", str(general_share), "--math-share", str(math_share)]
    cmd += ["--max-tokens", str(max_tokens), "--exclude", *exclude_vol_paths]
    return _finish_run(subprocess.run(cmd, check=False).returncode)


@app.local_entrypoint()
def mixed(
    pron_vol_path: str = "/mnt/pron/sft-clean/train.jsonl",
    exclude_vol_paths: str = "/mnt/pron/heldout/check_set.jsonl,/mnt/pron/heldout/test.tsv",
    out_vol_path: str = "/mnt/pron/sft-mixed/train.jsonl",
    max_tokens: int = 2048,
    general_share: float = 0.25,
    math_share: float = 0.0,
) -> None:
    """Write the mixed SFT rows (data/make_mixed.py) to the Volume."""
    build_mixed.remote(
        pron_vol_path, exclude_vol_paths.split(","), out_vol_path, max_tokens, general_share, math_share
    )


@app.function(image=trainer_image, volumes={"/mnt/pron": volume}, secrets=[HF_SECRET], timeout=30 * 60)
def inspect_labels(dataset_vol_path: str, indices: list[int], max_length: int, padding_free: bool) -> list[dict]:
    """Rows through Halo's own text SFT path (the row map sft.py applies, then the collator it selects for this
    config: completion-only, marker `[/INST]`, unpacked): every trained span, and whether it ends on an EOS id.
    padding_free flattens the batch into one row, as a padding_free run does."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.collators.factory import select_data_collator
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids

    lines = Path(dataset_vol_path).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(lines[i]) for i in indices]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model_config = AutoConfig.from_pretrained(BASE_MODEL_ID)
    generation_config = GenerationConfig.from_pretrained(BASE_MODEL_ID)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    if padding_free:
        # What the loaded model resolves to for flattened rows; the collator refuses padding_free on any other kernel.
        model_config._attn_implementation = "flash_attention_2"
    process_row = build_chat_row_processor(tokenizer, max_length, "messages", eos_token_ids=eos_ids)
    features = [{k: v for k, v in process_row(r).items() if k in ("input_ids", "attention_mask")} for r in rows]
    collator = select_data_collator(
        tokenizer,
        padding_free=padding_free,
        train_on_completions_only=True,
        assistant_message_template="[/INST]",
        model_config=model_config,
        generation_config=generation_config,
        per_device_train_batch_size=len(features),
    )
    print(f"eos ids {sorted(eos_ids)} = {[tokenizer.convert_ids_to_tokens(i) for i in sorted(eos_ids)]}")
    print(f"collator: {type(collator).__name__}")
    batch = collator(features)
    report = []
    for i, (ids, labels) in enumerate(zip(batch["input_ids"].tolist(), batch["labels"].tolist(), strict=True)):
        spans, start = [], None
        for pos, label in enumerate([*labels, -100]):
            if label != -100 and start is None:
                start = pos
            elif label == -100 and start is not None:
                spans.append((start, pos))
                start = None
        entry = {
            "rows": indices if padding_free else [indices[i]],
            "tokens": len(ids) if padding_free else sum(features[i]["attention_mask"]),
            "spans": [
                {
                    "tokens": b - a,
                    "head": tokenizer.decode(ids[a : min(b, a + 12)]),
                    "last_tokens": tokenizer.convert_ids_to_tokens(ids[max(a, b - 3) : b]),
                    "ends_on_eos": ids[b - 1] in eos_ids,
                }
                for a, b in spans
            ],
        }
        print(json.dumps(entry, ensure_ascii=False)[:1500])
        report.append(entry)
    return report


@app.local_entrypoint()
def labels(
    dataset_vol_path: str = "/mnt/pron/sft-clean/train.jsonl",
    indices: str = "0,1",
    max_length: int = 512,
    padding_free: bool = False,
):
    """Print the trained spans of the rows at --indices (comma-separated line numbers, 0-based)."""
    inspect_labels.remote(dataset_vol_path, [int(i) for i in indices.split(",")], max_length, padding_free)


def _ministral_llm(max_model_len: int, enable_lora: bool):
    """The base model in offline vLLM, text only, with the hub chat template that training rendered rows with."""
    from vllm import LLM

    lora_kwargs = {"enable_lora": True, "max_lora_rank": 64} if enable_lora else {}
    return LLM(
        model=BASE_MODEL_ID,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0},
        **lora_kwargs,
    )


def _print_template_match(label: str, conversation: list[dict], reply) -> None:
    """Training renders rows with the hub's HF template; print whether vLLM's prompt tokens agree with it."""
    from transformers import AutoTokenizer

    hf_ids = AutoTokenizer.from_pretrained(BASE_MODEL_ID).apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=True
    )
    hf_ids = hf_ids["input_ids"] if hasattr(hf_ids, "keys") else hf_ids  # transformers 5 returns a BatchEncoding
    print(f"{label}: vLLM prompt tokens match the HF template: {list(reply.prompt_token_ids) == list(hf_ids)}")


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/pron": volume}, secrets=[HF_SECRET], timeout=60 * 60)
def predict_remote(rows_json: str, lora_vol_path: str = "") -> list[dict]:
    """Greedy replies of the base model (or base + LoRA) to every row's untagged and tagged prompt."""
    import sys

    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from answers import parse_answer

    rows = json.loads(rows_json)
    llm = _ministral_llm(max_model_len=1224, enable_lora=bool(lora_vol_path))
    lora = LoRARequest(LORA_MODEL_NAME, 1, lora_vol_path) if lora_vol_path else None
    params = SamplingParams(temperature=0.0, max_tokens=200)
    out = []
    for variant in ("untagged", "tagged"):
        convs = [r["prompts"][variant] for r in rows]
        replies = llm.chat(convs, params, lora_request=lora, use_tqdm=False)
        _print_template_match(variant, convs[0], replies[0])
        for r, rep in zip(rows, replies, strict=True):
            gen = rep.outputs[0]
            out.append(
                {
                    "id": r["id"],
                    "variant": variant,
                    "raw": gen.text,
                    "finish_reason": gen.finish_reason,
                    "n_tokens": len(gen.token_ids),
                    **parse_answer(gen.text),
                }
            )
    _finish_run(0)
    return out


@app.local_entrypoint()
def predict(out: str, check_set: str = "/home/ben/halo-logs/pron/check_set.jsonl", lora_vol_path: str = "") -> None:
    """Write predictions for check/score.py to --out."""
    rows = [json.loads(line) for line in Path(check_set).read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = predict_remote.remote(json.dumps(rows, ensure_ascii=False), lora_vol_path)
    Path(out).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
    print(f"{len(preds)} predictions -> {out}")


@app.function(image=run_eval_image, gpu="H100", volumes={"/mnt/pron": volume}, secrets=[HF_SECRET], timeout=60 * 60)
def run_eval_remote(eval_vol_path: str, lora_vol_path: str, n: int, seed: int, tag: str) -> dict[str, str]:
    """eval/run_eval.py on one H100 (base, or base + the adapter at lora_vol_path); outputs under /mnt/pron/eval/."""
    out, summary = f"/mnt/pron/eval/heldout_{tag}.jsonl", f"/mnt/pron/eval/heldout_{tag}.json"
    cmd = ["python3", "/root/pron/eval/run_eval.py", "--eval-file", eval_vol_path, "--n", str(n), "--seed", str(seed)]
    cmd += ["--out", out, "--summary", summary] + (["--lora", lora_vol_path] if lora_vol_path else [])
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    print(res.stderr[-3000:])
    _finish_run(res.returncode)
    return {
        "stdout": res.stdout,
        "preds": Path(out).read_text(encoding="utf-8"),
        "summary": Path(summary).read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def heldout_eval(
    tag: str,
    eval_vol_path: str = "/mnt/pron/heldout-v2/test.jsonl",
    lora_vol_path: str = "",
    n: int = 600,
    seed: int = 0,
    out_dir: str = "/home/ben/halo-logs/pron/v2/heldout",
) -> None:
    """Score base (no --lora-vol-path) or base + adapter on a seeded sample of an eval file on the Volume; writes
    <out_dir>/heldout_<tag>.{jsonl,json}."""
    result = run_eval_remote.remote(eval_vol_path, lora_vol_path, n, seed, tag)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"heldout_{tag}.jsonl").write_text(result["preds"], encoding="utf-8")
    (out / f"heldout_{tag}.json").write_text(result["summary"], encoding="utf-8")
    print(result["stdout"])


@app.function(
    image=general_guard_image, gpu="H100", volumes={"/mnt/pron": volume}, secrets=[HF_SECRET], timeout=90 * 60
)
def generate_general_guard(
    lora_vol_path: str, out_vol_path: str, max_tokens: int = 2048, adapters: dict[str, str] | None = None
) -> list[dict]:
    """Greedy answers of the base model, then of base + LoRA, to the same general_guard.py items in one vLLM engine.

    The answers go under each item's `base` and `tuned` keys. `adapters` (side name -> LoRA path) replaces
    lora_vol_path with several adapters, each answering under its side name after the one base pass, so every
    adapter is compared with the same base answers. One user turn, no system prompt, so the hub template adds its
    default one, as it does for any caller.
    """
    import sys

    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    import general_guard as gg

    items = gg.build_items()
    print("Items per category:", {c: sum(i["category"] == c for i in items) for c in gg.CATEGORIES})
    adapters = adapters or {"tuned": lora_vol_path}
    clashes = sorted(side for side in adapters if side == "base" or side in items[0])
    if clashes:
        raise ValueError(f"Adapter side names clash with item keys: {clashes}")
    loras = [("base", None)]
    loras += [
        (side, LoRARequest(f"{LORA_MODEL_NAME}-{side}", i, path)) for i, (side, path) in enumerate(adapters.items(), 1)
    ]
    llm = _ministral_llm(max_model_len=8192, enable_lora=True)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)
    convs = [[{"role": "user", "content": item["prompt"]}] for item in items]
    for side, lora in loras:
        replies = llm.chat(convs, params, lora_request=lora, use_tqdm=False)
        _print_template_match(side, convs[0], replies[0])
        for item, rep in zip(items, replies, strict=True):
            gen = rep.outputs[0]
            item[side] = {
                "text": gen.text,
                "finish_reason": gen.finish_reason,
                "completion_tokens": len(gen.token_ids),
            }

    Path(out_vol_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_vol_path).open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    _finish_run(0)
    return items


@app.local_entrypoint()
def general_guard(
    lora_vol_path: str = "/mnt/pron/checkpoints/ministral3-8b-pron-lora/checkpoint-1532",
    tag: str = "v1-e2",
    max_tokens: int = 2048,
    out_dir: str = "/home/ben/halo-logs/pron/guard",
) -> None:
    """Generate on Modal, then score here and write <out_dir>/general_guard_<tag>.{jsonl,json}."""
    import sys

    sys.path.insert(0, str(GENERAL_GUARD.parent))
    import general_guard as gg

    records = generate_general_guard.remote(lora_vol_path, f"/mnt/pron/eval/general_guard_{tag}.jsonl", max_tokens)
    summary = gg.summarize(gg.score_records(records))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"general_guard_{tag}.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out / f"general_guard_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(gg.render_table(summary))


@app.local_entrypoint()
def general_guard_shared_base(
    adapters: str = "v1.1a=/mnt/pron/checkpoints/ministral3-8b-pron-mix-r64/checkpoint-1704,"
    "v2.3=/mnt/pron/checkpoints/ministral3-8b-pron-v23/checkpoint-1704",
    tag: str = "shared-base_v1.1a-v2.3",
    max_tokens: int = 2048,
    out_dir: str = "/home/ben/halo-logs/pron/guard",
) -> None:
    """Several adapters (`name=path,...`) against one base pass in one engine, then each later adapter against each
    earlier one. Writes <out_dir>/general_guard_<tag>.jsonl (base and every adapter's answers per item) and .json
    (one general_guard.py summary per pair, keyed "<tuned> vs <base>"; in an adapter pair the earlier adapter fills
    the summary's base_* fields)."""
    import sys

    sys.path.insert(0, str(GENERAL_GUARD.parent))
    import general_guard as gg

    named = dict(entry.split("=", 1) for entry in adapters.split(","))
    records = generate_general_guard.remote(
        "", f"/mnt/pron/eval/general_guard_{tag}.jsonl", max_tokens, adapters=named
    )
    sides = ["base", *named]
    for rec in records:
        for side in sides:
            rec[side]["score"] = gg.score_item(rec, rec[side]["text"])
    pairs = [(sides[j], sides[i]) for i in range(len(sides)) for j in range(i + 1, len(sides))]
    summary = {}
    for tuned, base in pairs:
        pair_records = [{**rec, "base": rec[base], "tuned": rec[tuned]} for rec in records]
        summary[f"{tuned} vs {base}"] = gg.summarize(pair_records)
        print(f"\n{tuned} vs {base}\n{gg.render_table(summary[f'{tuned} vs {base}'])}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"general_guard_{tag}.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out / f"general_guard_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
