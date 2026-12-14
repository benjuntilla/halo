"""Score a pronunciation model on a seeded sample of an eval file: one command, every metric printed.

The model gets the tag-free v2 prompt (check/prepare.py's untagged_prompt: SYSTEM and `Name: <name>`), its reply is
parsed by check/answers.py, and the answer is scored against the row's gold reading:

  ipa PER / EM        "ipa" against the v2 target: the native reading, or the English one for an English-only row
  native PER / EM     rows with a native reading
  language acc        "language" against the native language ("en" for an English-only row)
  English PER / EM    rows with an English reading; the prediction is "english.ipa", or "ipa" when the model
                      answered language "en"
  respell EM / CER    rows with an English respelling, against "english.respell" (case kept); CER is the character
                      edit distance over the gold length, 1.0 when the reply has none

PER is the notation-agnostic phone error rate of check/ipa_metrics.py (stress, syllable dots and tie bars dropped);
a missing reading scores 1.0. Eval rows are the merged dataset's (name, native_lang, native_ipa, english_ipa,
english_respell, kind, source; e.g. dataset/test.jsonl) or the check set's (name, lang, ipa), which has no English
gold. --n rows are sampled with --seed, an equal share from each --stratify group (all rows when --n is 0).

Backends: vLLM in-process (the Halo vLLM image, one GPU): --model plus --lora (a local adapter directory or a
HuggingFace repo id) for base + adapter; or any OpenAI-compatible server: --base-url, --model, and the key in the
env var --api-key-env names. From experiments/ben-pronunciation/:

  python3 eval/run_eval.py --eval-file /data/test.jsonl --n 600 --seed 0 \
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --lora /adapters/pron-v2 --out /tmp/pred_v2.jsonl
  python3 eval/run_eval.py --eval-file /data/test.jsonl --n 600 --seed 0 \
      --base-url https://openrouter.ai/api/v1 --model google/gemini-4-carbon --api-key-env OPENROUTER_API_KEY \
      --max-tokens 4000
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "check"))
from answers import parse_answer  # noqa: E402
from ipa_metrics import edit_distance, score  # noqa: E402
from prepare import untagged_prompt  # noqa: E402

LORA_NAME = "pron"


def gold(row: dict) -> dict:
    """The v2 gold answer of an eval row: language, ipa, native_ipa, english_ipa, english_respell."""
    if "native_ipa" not in row:  # check set row: name, lang, ipa
        return {
            "language": row["lang"],
            "ipa": row["ipa"],
            "native_ipa": row["ipa"],
            "english_ipa": None,
            "english_respell": None,
        }
    native, english = row.get("native_ipa"), row.get("english_ipa")
    return {
        "language": row["native_lang"] if native else "en",
        "ipa": native or english,
        "native_ipa": native,
        "english_ipa": english,
        "english_respell": row.get("english_respell"),
    }


def sample_rows(rows: list[dict], n: int, seed: int, stratify: list[str]) -> list[dict]:
    """n rows, an equal share per stratum (the first n % strata strata in sorted order get one more), in a seeded
    order; every row when n is 0."""
    if n <= 0:
        return rows
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        strata[tuple(r.get(k) for k in stratify)].append(r)
    rng = random.Random(seed)
    keys = sorted(strata, key=str)
    out = []
    for i, key in enumerate(keys):
        quota = n // len(keys) + (i < n % len(keys))
        if quota > len(strata[key]):
            raise SystemExit(f"stratum {key} has {len(strata[key])} rows, {quota} needed")
        out += rng.sample(strata[key], quota)
    return out


def english_prediction(pred: dict) -> str | None:
    if pred.get("english_ipa"):
        return pred["english_ipa"]
    return pred.get("ipa") if pred.get("language") == "en" else None


def row_metrics(g: dict, pred: dict) -> dict[str, float]:
    """One row's metrics of the module docstring against its gold answer g (gold()'s keys); a metric whose gold
    reading the row lacks is left out."""
    m: dict[str, float] = {"parsed": pred.get("ipa") is not None}
    m["ipa_per"], m["ipa_em"] = score(pred.get("ipa"), g["ipa"], agnostic=True)
    m["language_acc"] = (pred.get("language") or "") == g["language"]
    if g["native_ipa"]:
        m["native_per"], m["native_em"] = score(pred.get("ipa"), g["native_ipa"], agnostic=True)
    if g["english_ipa"]:
        m["english_per"], m["english_em"] = score(english_prediction(pred), g["english_ipa"], agnostic=True)
    if g["english_respell"]:
        hyp = pred.get("english_respell") or ""
        ref = g["english_respell"]
        m["respell_em"] = hyp == ref
        m["respell_cer"] = min(1.0, edit_distance(hyp, ref) / len(ref)) if hyp else 1.0
    return m


def score_rows(rows: list[dict], preds: list[dict]) -> dict:
    """Every metric of the module docstring, overall and per stratum key "kind/source"."""
    cols: dict[str, list[float]] = defaultdict(list)
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for row, pred in zip(rows, preds, strict=True):
        g = gold(row)
        m = row_metrics(g, pred)
        for key, value in m.items():
            cols[key].append(value)
        by_stratum[f"{row.get('kind') or g['language']}/{row.get('source') or 'check'}"].append(m["ipa_per"])
    summary: dict = {"rows": len(rows)}
    for key, values in cols.items():
        summary[key] = {"mean": statistics.mean(values), "n": len(values)}
    summary["ipa_per_by_stratum"] = {
        k: {"mean": statistics.mean(v), "n": len(v)} for k, v in sorted(by_stratum.items())
    }
    return summary


def render(summary: dict, label: str) -> str:
    lines = [f"{label}: {summary['rows']} rows", "| metric | value | rows |", "|---|---|---|"]
    for key in (
        "parsed",
        "language_acc",
        "ipa_per",
        "ipa_em",
        "native_per",
        "native_em",
        "english_per",
        "english_em",
        "respell_em",
        "respell_cer",
    ):
        if key in summary:
            m = summary[key]
            pct = key.endswith(("_em", "_acc")) or key == "parsed"
            lines.append(
                f"| {key} | {100 * m['mean']:.1f}% | {m['n']} |" if pct else f"| {key} | {m['mean']:.3f} | {m['n']} |"
            )
    for key, m in summary["ipa_per_by_stratum"].items():
        lines.append(f"| ipa_per {key} | {m['mean']:.3f} | {m['n']} |")
    return "\n".join(lines)


def generate_vllm(convs: list[list[dict]], args: argparse.Namespace) -> list[str]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    lora = None
    if args.lora:
        path = args.lora
        if not Path(path).exists():
            from huggingface_hub import snapshot_download

            path = snapshot_download(args.lora)
        lora = LoRARequest(LORA_NAME, 1, path)
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0},
        seed=args.sampling_seed,
        **({"enable_lora": True, "max_lora_rank": args.max_lora_rank} if lora else {}),
    )
    params = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.sampling_seed
    )
    replies = llm.chat(convs, params, lora_request=lora, use_tqdm=False)
    return [r.outputs[0].text for r in replies]


def generate_openai(convs: list[list[dict]], args: argparse.Namespace) -> list[str]:
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    url = args.base_url.rstrip("/") + "/chat/completions"

    def chat(messages: list[dict]) -> str:
        body = {
            "model": args.model,
            "messages": messages,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.sampling_seed,
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        return list(ex.map(chat, convs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval-file", type=Path, required=True, help="merged-dataset JSONL (test.jsonl) or check set")
    p.add_argument("--n", type=int, default=600, help="rows to sample; 0 scores every row")
    p.add_argument("--seed", type=int, default=0, help="seed of the row sample")
    p.add_argument("--stratify", default="kind,source", help="comma-separated row fields the sample is balanced on")
    p.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    p.add_argument("--lora", default="", help="vLLM only: adapter directory or HuggingFace repo id")
    p.add_argument("--base-url", default="", help="OpenAI-compatible server instead of in-process vLLM")
    p.add_argument("--api-key-env", default="", help="env var holding the server's API key")
    p.add_argument("--workers", type=int, default=8, help="concurrent requests to --base-url")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--sampling-seed", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-lora-rank", type=int, default=64)
    p.add_argument("--out", type=Path, help="write one JSONL line per row: name, gold, raw reply, parsed answer")
    p.add_argument("--summary", type=Path, help="write the metrics as JSON")
    args = p.parse_args()

    rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = sample_rows(rows, args.n, args.seed, [k for k in args.stratify.split(",") if k])
    convs = [untagged_prompt(r["name"]) for r in rows]
    texts = generate_openai(convs, args) if args.base_url else generate_vllm(convs, args)
    preds = [parse_answer(t) for t in texts]
    summary = score_rows(rows, preds)
    summary["settings"] = {k: str(v) for k, v in vars(args).items() if k not in ("out", "summary")}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for row, text, pred in zip(rows, texts, preds, strict=True):
                f.write(
                    json.dumps({"name": row["name"], "gold": gold(row), "raw": text, **pred}, ensure_ascii=False)
                    + "\n"
                )
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    label = f"{args.model}{' + ' + args.lora if args.lora else ''} on {args.eval_file.name}, seed {args.seed}"
    print(render(summary, label))


if __name__ == "__main__":
    main()
