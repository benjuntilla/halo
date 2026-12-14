"""Mix the tag-free pronunciation rows with general chat rows from UltraChat 200K, the data of Halo's Ministral 3 SFT
recipes (examples/sft/ministral3/), so the adapter keeps answering long, open requests and stopping at their end.

Runs in the Halo image (datasets, transformers): configs/modal_pron.py::build_mixed. General rows come from
HuggingFaceH4/ultrachat_200k's train_sft split at a pinned revision, shuffled with --seed, multi-turn kept. Each gets
GENERAL_SYSTEM as its system prompt, since the hub template otherwise adds its dated default. A general row is
skipped when its roles do not alternate user/assistant or a turn is empty, when it mentions a held-out name
(eval/contamination.py's mention rule), or when its rendered conversation is over --max-tokens (Halo drops a row over
max_length, which would shift the mix). The output is every pronunciation row plus enough general rows to make
--general-share of the total, shuffled with --seed:

  python3 data/make_mixed.py --pron /mnt/pron/sft-clean/train.jsonl \
      --exclude /mnt/pron/heldout/check_set.jsonl /mnt/pron/heldout/test.tsv \
      --out /mnt/pron/sft-mixed/train.jsonl

--math-share takes that share of the general rows from MetaMathQA (meta-math/MetaMathQA, MIT, pinned revision),
only its MATH-derived types (MATH_AnsAug, MATH_Rephrased, MATH_SV, MATH_FOBAR): its GSM_* types rewrite GSM8K's train
questions, and the general guard scores GSM8K's test split. A math row is skipped like a chat row, and also when its
question, or the MATH question it was made from, equals or contains a GSM8K test question (whitespace and case
folded); UltraChat rows are checked against GSM8K's test questions the same way.

General rows are {"messages": [system, user, assistant, ...], "source": "ultrachat_200k" or "metamathqa", ...}; they
carry no "name", which is how eval/contamination.py tells them from pronunciation rows.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from contamination import NameMentions, read_names, row_text  # noqa: E402

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
METAMATH = "meta-math/MetaMathQA"
METAMATH_REVISION = "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18"
METAMATH_FILE = "MetaMathQA-395K.json"
GSM8K = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"  # ben-cpt-poker/eval/general_guard.py's pin
GENERAL_SYSTEM = "You are a helpful assistant."
BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def general_row(row: dict) -> dict | None:
    """An UltraChat row with GENERAL_SYSTEM prepended, or None when its turns do not alternate or one is empty."""
    messages = row["messages"]
    roles = [m["role"] for m in messages]
    if not messages or roles != ["user", "assistant"] * (len(messages) // 2):
        return None
    if any(not m["content"].strip() for m in messages):
        return None
    return {
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM},
            *({"role": m["role"], "content": m["content"]} for m in messages),
        ],
        "source": "ultrachat_200k",
        "prompt_id": row["prompt_id"],
    }


def math_row(row: dict) -> dict | None:
    """A MetaMathQA row of a MATH-derived type as a chat row with GENERAL_SYSTEM, else None."""
    if not row["type"].startswith("MATH_") or not row["query"].strip() or not row["response"].strip():
        return None
    return {
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM},
            {"role": "user", "content": row["query"]},
            {"role": "assistant", "content": row["response"]},
        ],
        "source": "metamathqa",
        "type": row["type"],
        "original_question": row["original_question"],
    }


def fold_question(text: str) -> str:
    return " ".join(text.casefold().split())


class Gsm8kTest:
    """GSM8K test questions, found in a text by equality or containment after fold_question."""

    def __init__(self, questions: list[str]) -> None:
        self.questions = [fold_question(q) for q in questions]

    def found_in(self, *texts: str) -> bool:
        folded = [fold_question(t) for t in texts if t]
        return any(q in t for t in folded for q in self.questions)


def take_rows(source, n: int, make_row, mentions: NameMentions, gsm8k: Gsm8kTest, tokenizer, max_tokens: int,
              skipped: Counter) -> tuple[list[dict], list[int], int]:
    """The first n usable rows of source: (rows, their token counts, source rows examined)."""
    rows: list[dict] = []
    lengths: list[int] = []
    examined = 0
    for row in source:
        if len(rows) == n:
            break
        examined += 1
        out_row = make_row(row)
        if out_row is None:
            skipped["turns or type"] += 1
            continue
        text = row_text(out_row)
        if mentions.find_all(text):
            skipped["held-out name mentioned"] += 1
            continue
        if gsm8k.found_in(text, out_row.get("original_question", "")):
            skipped["GSM8K test question"] += 1
            continue
        ids = tokenizer.apply_chat_template(out_row["messages"], tokenize=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids  # transformers 5 returns a BatchEncoding
        if len(ids) > max_tokens:
            skipped[f"over {max_tokens} tokens"] += 1
            continue
        rows.append(out_row)
        lengths.append(len(ids))
    if len(rows) < n:
        raise RuntimeError(f"{len(rows)} usable rows, {n} needed")
    return rows, lengths, examined


def main() -> None:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pron", type=Path, required=True, help="data/make_sft.py rows")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="held-out files (check set, test split)")
    p.add_argument("--general-share", type=float, default=0.25, help="general rows as a share of all output rows")
    p.add_argument("--math-share", type=float, default=0.0, help="MetaMathQA rows as a share of the general rows")
    p.add_argument("--max-tokens", type=int, default=2048, help="the training max_length")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    pron = [json.loads(line) for line in args.pron.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_general = round(len(pron) * args.general_share / (1 - args.general_share))
    n_math = round(n_general * args.math_share)
    mentions = NameMentions(name for path in args.exclude for name in read_names(path))
    gsm8k = Gsm8kTest(load_dataset(GSM8K, "main", split="test", revision=GSM8K_REVISION)["question"])
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    skipped: Counter[str] = Counter()
    general: list[dict] = []
    lengths: list[int] = []
    if n_math:
        path = hf_hub_download(METAMATH, METAMATH_FILE, repo_type="dataset", revision=METAMATH_REVISION)
        metamath = json.loads(Path(path).read_text(encoding="utf-8"))
        random.Random(args.seed).shuffle(metamath)
        math_skipped: Counter[str] = Counter()
        rows, math_lengths, examined = take_rows(
            metamath, n_math, math_row, mentions, gsm8k, tokenizer, args.max_tokens, math_skipped
        )
        general += rows
        lengths += math_lengths
        print(f"{METAMATH}: {len(rows)} rows ({dict(Counter(r['type'] for r in rows))}) from {examined} examined; "
              f"skipped {dict(math_skipped)}; tokens mean {statistics.mean(math_lengths):.0f}")
    ultrachat = load_dataset(ULTRACHAT, split="train_sft", revision=ULTRACHAT_REVISION).shuffle(seed=args.seed)
    rows, chat_lengths, examined = take_rows(
        ultrachat, n_general - n_math, general_row, mentions, gsm8k, tokenizer, args.max_tokens, skipped
    )
    general += rows
    lengths += chat_lengths
    rows = pron + general
    random.Random(args.seed).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    turns = Counter((len(r["messages"]) - 1) // 2 for r in general)
    print(
        f"wrote {len(rows)} rows to {args.out}: {len(pron)} pronunciation, {len(general)} general "
        f"({len(general) / len(rows):.1%}; {n_math} math) from {examined} UltraChat rows examined; "
        f"skipped {dict(skipped)}; general tokens mean {statistics.mean(lengths):.0f}, "
        f"median {statistics.median(lengths):.0f}, total {sum(lengths)}; user turns {dict(sorted(turns.items()))}"
    )


if __name__ == "__main__":
    main()
