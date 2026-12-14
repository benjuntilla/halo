"""Build tag-free SFT chat rows: the check's system prompt, `Name: <name>`, and a compact JSON answer.

Input is one split, either say-my-name's TSV (name, lang, kind, ipa) or a JSONL in the merged dataset's schema
(name, native_lang, native_ipa, english_ipa, english_respell, kind, source). A name is dropped when it matches any
name of an --exclude file (check set, test split, fresh pool) under eval/contamination.py's rules: the same folded
spelling (casefold, diacritics stripped), a shared folded token (4 or more characters, function words and honorifics
skipped), or folded spellings one edit apart (names of 4 or more folded characters). Held-out names never reach
training.

  python3 experiments/ben-pronunciation/data/make_sft.py --input /home/ben/halo-logs/pron/dataset/train.jsonl \
      --exclude /home/ben/halo-logs/pron/check_set.jsonl /home/ben/halo-logs/pron/dataset/test.jsonl \
      /home/ben/halo-logs/pron/dataset/fresh_pool.jsonl --max-lang-share 0.15 \
      --out /home/ben/halo-logs/pron/sft-v2/train.jsonl

Each output row is {"messages": [system, user, assistant], "name", "native_lang", "kind", "source"}. The assistant
turn is answer_v2(row) as one-line JSON, keys in this order:

  {"language": native_lang, "ipa": native_ipa, "english": {"ipa": english_ipa, "respell": english_respell} or null}

A row with only an English reading answers language "en" with the English IPA as "ipa", and keeps its "english"
object (the respelling lives there). "respell" is null when the source has no respelling.

--max-lang-share caps each answer language at that share of the output rows. Rows with an English reading and
say-my-name rows are always kept; a language over the cap loses its other rows, lowest seeded hash of (name, ipa)
kept first, until it fits. A language whose kept rows alone are over the cap stays over it. --max-en-share caps
the English-only answers ("language": "en") the same way but with no row exempt, so names read only in English do
not teach the model to read every name as English; a native answer's "english" object is untouched.

--fill-respell writes data/respell.py's respelling of the English IPA where the source gives none, so every
"english" object carries a respelling. --say-my-name-weight N writes each say-my-name row N times, so the personal
names of the check set's source are not outnumbered by places. Both caps count the weighted rows.

v2.1 (README "Training v2.1"):

  python3 data/make_sft.py --input /home/ben/halo-logs/pron/dataset_v21/train.jsonl \
      --exclude /home/ben/halo-logs/pron/check_set.jsonl /home/ben/halo-logs/pron/dataset_v21/test.jsonl \
      /home/ben/halo-logs/pron/dataset_v21/fresh_pool.jsonl --max-lang-share 0.15 --max-en-share 0.08 \
      --fill-respell --say-my-name-weight 2 --out /home/ben/halo-logs/pron/sft-v21/train.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "check"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from contamination import HeldOutNames  # noqa: E402
from prepare import untagged_prompt  # noqa: E402
from respell import respell  # noqa: E402


def read_split(path: Path) -> list[dict]:
    if path.suffix == ".tsv":
        with path.open(encoding="utf-8") as f:
            return [
                {
                    "name": r["name"],
                    "native_lang": r["lang"],
                    "native_ipa": r["ipa"],
                    "kind": r["kind"],
                    "source": "say-my-name",
                }
                for r in csv.DictReader(f, delimiter="\t")
            ]
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raise ValueError(f"{path}: expected a say-my-name .tsv or a merged-dataset .jsonl")


def held_out_names(paths: list[Path]) -> HeldOutNames:
    return HeldOutNames(r["name"] for path in paths for r in read_split(path))


def answer_v2(row: dict, fill_respell: bool = False) -> dict | None:
    """The v2 answer of a merged-dataset row, or None when it has no reading. fill_respell: a missing respelling is
    data/respell.py's respelling of the English IPA."""
    native_ipa = (row.get("native_ipa") or "").strip()
    english_ipa = (row.get("english_ipa") or "").strip()
    respelling = (row.get("english_respell") or "").strip() or None
    if english_ipa and respelling is None and fill_respell:
        respelling = respell(english_ipa) or None
    english = {"ipa": english_ipa, "respell": respelling} if english_ipa else None
    if native_ipa and row.get("native_lang"):
        return {"language": row["native_lang"], "ipa": native_ipa, "english": english}
    if english_ipa:
        return {"language": "en", "ipa": english_ipa, "english": english}
    return None


def sft_row(row: dict, answer: dict) -> dict:
    return {
        "messages": [
            *untagged_prompt(row["name"]),
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
        "name": row["name"],
        "native_lang": answer["language"],
        "kind": row.get("kind") or "",
        "source": row.get("source") or "",
    }


def always_kept(row: dict) -> bool:
    return json.loads(row["messages"][-1]["content"])["english"] is not None or row["source"] == "say-my-name"


def cap_languages(
    rows: list[dict], max_share: float, seed: int, lang_shares: dict[str, float] | None = None
) -> tuple[list[dict], dict[str, int]]:
    """Rows with each language at most max_share of the result (always_kept rows exempt), in input order, and the
    rows each capped language lost. A language in lang_shares is capped at its own share with no row exempt. The
    result size N is the largest fixed point of N = sum of per-language min(rows, max(floor, floor(share * N))).
    Repeated rows (say-my-name weighting) count once per copy and are kept or dropped together."""
    lang_shares = lang_shares or {}
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lang[r["native_lang"]].append(r)

    def exempt(lang: str, row: dict) -> bool:
        return lang not in lang_shares and always_kept(row)

    kept_floor = {lang: sum(exempt(lang, r) for r in lang_rows) for lang, lang_rows in by_lang.items()}
    total = len(rows)
    while True:
        quotas = {lang: max(kept_floor[lang], int(lang_shares.get(lang, max_share) * total)) for lang in by_lang}
        new_total = sum(min(len(v), quotas[lang]) for lang, v in by_lang.items())
        if new_total == total:
            break
        total = new_total
    keep: set[int] = set()
    lost: dict[str, int] = {}
    for lang, lang_rows in by_lang.items():
        quota = quotas[lang]
        if len(lang_rows) <= quota:
            keep.update(id(r) for r in lang_rows)
            continue
        others = sorted(
            (r for r in lang_rows if not exempt(lang, r)),
            key=lambda r: hashlib.sha256(f"{seed}:{r['name']}:{r['messages'][-1]['content']}".encode()).digest(),
        )
        chosen = [r for r in lang_rows if exempt(lang, r)] + others[: quota - kept_floor[lang]]
        keep.update(id(r) for r in chosen)
        lost[lang] = len(lang_rows) - len(chosen)
    return [r for r in rows if id(r) in keep], lost


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, required=True, help="say-my-name <split>.tsv or merged-dataset <split>.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="held-out files whose names never reach the output (check_set.jsonl, test split, fresh pool)",
    )
    p.add_argument("--max-lang-share", type=float, default=1.0, help="cap on any one answer language's share of rows")
    p.add_argument("--max-en-share", type=float, default=None, help="cap on English-only answers, no row exempt")
    p.add_argument("--fill-respell", action="store_true", help="respell English IPA that has no source respelling")
    p.add_argument("--say-my-name-weight", type=int, default=1, help="copies of each say-my-name row")
    p.add_argument("--seed", type=int, default=42, help="seed of the hash that picks the rows a capped language keeps")
    args = p.parse_args()

    held_out = held_out_names(args.exclude)
    dropped: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    out = []
    for row in read_split(args.input):
        name = (row.get("name") or "").strip()
        answer = answer_v2(row, args.fill_respell)
        if not name or answer is None:
            dropped["no reading"] += 1
            continue
        rule = held_out.match(name)
        if rule is not None:
            dropped[f"held-out {rule}"] += 1
            continue
        content = json.dumps(answer, ensure_ascii=False)
        if (name, content) in seen:
            dropped["duplicate"] += 1
            continue
        seen.add((name, content))
        out.append(sft_row({**row, "name": name}, answer))
    print(f"{len(out)} rows after filters; dropped {dict(dropped)}")
    if args.say_my_name_weight > 1:
        out = [copy for r in out for copy in ([r] * (args.say_my_name_weight if r["source"] == "say-my-name" else 1))]
        print(f"say-my-name rows x{args.say_my_name_weight}: {len(out)} rows")
    lang_shares = {"en": args.max_en_share} if args.max_en_share is not None else {}
    if args.max_lang_share < 1.0 or lang_shares:
        out, lost = cap_languages(out, args.max_lang_share, args.seed, lang_shares)
        print(f"language cap {args.max_lang_share:.0%}, en {args.max_en_share}: dropped {sum(lost.values())} rows {lost}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    langs = Counter(r["native_lang"] for r in out)
    english = sum(json.loads(r["messages"][-1]["content"])["english"] is not None for r in out)
    sources = Counter(r["source"] for r in out)
    print(
        f"wrote {len(out)} rows to {args.out}: {english} with an English reading, sources {dict(sources)}; "
        f"languages {dict(langs.most_common())}"
    )


if __name__ == "__main__":
    main()
