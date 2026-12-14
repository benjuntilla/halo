"""Build the Day-1 check set: a language-stratified sample of say-my-name's test split, with LLM prompts.

say-my-name (saraelhark/say-my-name, CC BY-SA 4.0) is 46% Polish, so a per-name average is mostly a
Polish score. We sample up to --per-lang names per language and report both averages.

  python3 experiments/ben-pronunciation/check/prepare.py --test test.tsv --out check_set.jsonl

The prompts carry SYSTEM, the v2 output prompt that data/make_sft.py trains under. The check_set.jsonl the v1 and
v1.1 numbers used carries the v1 prompt (name and native IPA only); the same seed and test.tsv give the same 382
names and ids.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

LANG_NAMES = {
    "ar": "Arabic", "de": "German", "es": "Spanish", "fr": "French",
    "it": "Italian", "pl": "Polish", "tr": "Turkish", "vi": "Vietnamese",
}

SYSTEM = (
    "You give the pronunciation of names of people and places. Reply with only a JSON object: "
    '{"language": "<ISO 639-1 code of the language the name is pronounced in>", '
    '"ipa": "<pronunciation in that language, in IPA, without slashes>", '
    '"english": {"ipa": "<established English pronunciation, in IPA, without slashes>", '
    '"respell": "<English respelling with the stressed syllable in capitals, or null>"} '
    "or null when the name has no established English pronunciation}"
)


def untagged_prompt(name: str) -> list[dict[str, str]]:
    """The tag-free prompt: the name only. Training rows (data/make_sft.py) use it too."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Name: {name}"},
    ]


def prompts(name: str, lang: str) -> dict[str, list[dict[str, str]]]:
    return {
        "untagged": untagged_prompt(name),
        "tagged": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Name: {name}\nLanguage: {LANG_NAMES[lang]} ({lang})"},
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--test", type=Path, required=True, help="say-my-name splits/test.tsv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-lang", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    by_lang: dict[str, list[dict[str, str]]] = defaultdict(list)
    with args.test.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            by_lang[row["lang"]].append(row)
    rng = random.Random(args.seed)
    out = []
    for lang in sorted(by_lang):
        rows = by_lang[lang]
        for row in rng.sample(rows, min(args.per_lang, len(rows))):
            out.append({"id": f"{lang}:{row['name']}", "name": row["name"], "lang": lang, "ipa": row["ipa"],
                        "prompts": prompts(row["name"], lang)})
    with args.out.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {lang: sum(r["lang"] == lang for r in out) for lang in sorted(by_lang)}
    print(f"wrote {len(out)} names to {args.out}: {counts}")


if __name__ == "__main__":
    main()
