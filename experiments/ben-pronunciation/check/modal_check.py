"""Day-1 pronunciation check on Modal: untuned LLM baselines (vLLM, greedy), the byt5 specialist, tokenizers.

  cd experiments/ben-pronunciation/check
  modal run modal_check.py::main --check-set /home/ben/halo-logs/pron/check_set.jsonl --out-dir /home/ben/halo-logs/pron

Writes one predictions JSONL per system into --out-dir; score.py scores them. The base-model bake-off candidates:

  modal run modal_check.py::main --check-set ... --out-dir ... --no-byt5 \
    --models unsloth/gpt-oss-20b-BF16,mistralai/Ministral-3-8B-Instruct-2512-BF16
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from answers import parse_answer

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
app = modal.App("halo-pron-check")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "command -v python >/dev/null || ln -s \"$(command -v python3)\" /usr/local/bin/python",
        f"uv pip install --system --no-cache 'modal=={modal.__version__}'",
    )
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("answers")
)
cpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_python_source("answers")
)
# Shares the poker experiment's volume so the Hub cache (Gemma 4 26B-A4B) is reused.
volume = modal.Volume.from_name("halo-cpt-poker", create_if_missing=True, version=2)


def _hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    path = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    raise RuntimeError("No HuggingFace token: set HF_TOKEN through varlock or run `hf auth login`.")


HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _hf_token()})

# gpt-oss answers in harmony: an analysis channel (its reasoning, at the hub template's default effort, medium)
# and then the final channel. The reasoning needs a far larger budget than a direct answer, and only the final
# channel is parsed, so a draft JSON inside the reasoning never counts as the answer.
HARMONY_FINAL = "<|channel|>final<|message|>"
HARMONY_MAX_TOKENS = 8192


def _final_text(model_id: str, text: str) -> str:
    if "gpt-oss" not in model_id:
        return text
    _, sep, final = text.rpartition(HARMONY_FINAL)
    return final if sep else ""


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=[HF_SECRET], timeout=60 * 60)
def llm_predict(model_id: str, rows_json: str) -> list[dict]:
    from vllm import LLM, SamplingParams

    rows = json.loads(rows_json)
    harmony = "gpt-oss" in model_id
    max_tokens = HARMONY_MAX_TOKENS if harmony else 200
    llm_kwargs = {"limit_mm_per_prompt": {"image": 0}} if "Ministral-3" in model_id else {}
    llm = LLM(model=model_id, max_model_len=max_tokens + 1024, gpu_memory_utilization=0.88, enable_prefix_caching=True,
              **llm_kwargs)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, skip_special_tokens=not harmony)
    out = []
    for variant in ("untagged", "tagged"):
        replies = llm.chat([r["prompts"][variant] for r in rows], params, use_tqdm=False)
        for r, rep in zip(rows, replies):
            gen = rep.outputs[0]
            out.append({"id": r["id"], "variant": variant, "raw": gen.text, "finish_reason": gen.finish_reason,
                        "n_tokens": len(gen.token_ids), **parse_answer(_final_text(model_id, gen.text))})
    volume.commit()
    return out


@app.function(image=cpu_image, cpu=8, memory=16384, volumes={"/mnt/halo": volume}, secrets=[HF_SECRET], timeout=60 * 60)
def byt5_and_tokenizers(rows_json: str, tokenizer_ids: list[str], byt5: bool = True) -> dict:
    from transformers import AutoTokenizer

    rows = json.loads(rows_json)
    preds = byt5_predict(rows) if byt5 else None

    # How each candidate tokenizer splits IPA: tokens per IPA character over the gold strings.
    gold = [r["ipa"] for r in rows]
    n_chars = sum(len(g) for g in gold)
    tok_stats = {}
    for tid in tokenizer_ids:
        t = AutoTokenizer.from_pretrained(tid)
        n_tok = sum(len(t(g, add_special_tokens=False)["input_ids"]) for g in gold)
        roundtrip = sum(t.decode(t(g, add_special_tokens=False)["input_ids"]) == g for g in gold) / len(gold)
        tok_stats[tid] = {"tokens_per_ipa_char": round(n_tok / n_chars, 3), "lossless_roundtrip": round(roundtrip, 3)}
    volume.commit()
    return {"byt5": preds, "tokenizers": tok_stats}


def byt5_predict(rows: list[dict]) -> list[dict]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("saraelhark/say-my-name-byt5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("saraelhark/say-my-name-byt5-small").eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            enc = tok([f"{r['lang']}: {r['name']}" for r in batch], return_tensors="pt", padding=True)
            dec = tok.batch_decode(model.generate(**enc, max_length=64), skip_special_tokens=True)
            preds += [{"id": r["id"], "variant": "tagged", "ipa": d.strip(), "language": r["lang"]} for r, d in zip(batch, dec)]
    return preds


@app.local_entrypoint()
def main(check_set: str, out_dir: str, models: str = "google/gemma-4-26B-A4B-it,google/gemma-4-E4B-it,Qwen/Qwen3-4B-Instruct-2507",
         byt5: bool = True) -> None:
    rows_json = Path(check_set).read_text(encoding="utf-8").replace("\n", ",").rstrip(",")
    rows_json = f"[{rows_json}]"
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    out = Path(out_dir)

    cpu_call = byt5_and_tokenizers.spawn(rows_json, model_ids, byt5)
    llm_calls = {m: llm_predict.spawn(m, rows_json) for m in model_ids}
    for m, call in llm_calls.items():
        preds = call.get()
        path = out / f"pred_{m.split('/')[-1]}.jsonl"
        path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
        print(f"{m}: {len(preds)} predictions -> {path}")
    res = cpu_call.get()
    if byt5:
        (out / "pred_byt5.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in res["byt5"]), encoding="utf-8")
    tok_path = out / "tokenizers.json"
    tok_stats = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.is_file() else {}
    tok_path.write_text(json.dumps(tok_stats | res["tokenizers"], indent=2), encoding="utf-8")
    print("tokenizers:", json.dumps(res["tokenizers"]))
