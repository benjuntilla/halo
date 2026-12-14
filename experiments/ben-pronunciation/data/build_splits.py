"""Merge the Wikipedia and say-my-name rows and split them by spelling into train / dev / test / fresh_pool.

A spelling group holds every row whose name has the same folded form (casefolded, diacritics and punctuation
removed), and a multi-word name joins the group of each of its words that is also a whole name somewhere in the
data. A group lands in one split as a whole, so no spelling or near-twin crosses splits. The split of a group is a
hash of its key (its smallest folded name); fresh_pool is a held-back hash slice that no training run reads.
Groups holding a name of the Day-1 check set (--pin-test) go to test, so the Day-1 numbers stay comparable. The pin
comes first: groups larger than --max-group-share of the rows go to train, so one chain of shared names cannot fill
a held-out split, but the rows of a check-set spelling inside such a group go to test on their own. Those rows are
the one exception to whole-group splits; the leak check skips them, and data/make_sft.py's check-set exclude drops
the training rows that share a token with them or sit one edit away.

  python3 build_splits.py --wiki /home/ben/halo-logs/pron/dataset/wikipedia.jsonl \
      --say-my-name /home/ben/halo-logs/pron/names_ipa.tsv --out /home/ben/halo-logs/pron/dataset
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

FIELDS = ("name", "wiki_title", "qid", "kind", "english_ipa", "english_respell", "native_lang", "native_ipa", "source")
SPLITS = ("train", "dev", "test", "fresh_pool")
# Per-mille hash buckets of a group key: [0, 100) fresh_pool, [100, 150) test, [150, 200) dev, the rest train.
BUCKETS = (("fresh_pool", 100), ("test", 150), ("dev", 200), ("train", 1000))
SALT = "halo-pronunciation-split-v1"
_FOLD_LETTERS = {"ł": "l", "đ": "d", "ð": "d", "þ": "th", "ø": "o", "æ": "ae", "œ": "oe", "ß": "ss", "ı": "i",
                 "ħ": "h"}


def normalise(text: str | None) -> str | None:
    if text is None:
        return None
    s = " ".join(unicodedata.normalize("NFC", text).split())
    return s or None


def fold(name: str) -> str:
    """Case- and diacritic-folded form: twins like 'José'/'jose' and 'Jean-Paul'/'Jean Paul' fold together."""
    s = "".join(_FOLD_LETTERS.get(c, c) for c in name.casefold())
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[\W_]+", " ", s).split())


def load_wikipedia(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append({k: row.get(k) for k in FIELDS})
    return rows


def load_say_my_name(path: Path) -> list[dict]:
    """say-my-name rows without their tags: the language becomes the native reading's language; the given/surname
    tag is dropped. Every row is a personal name."""
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rows.append({"name": rec["name"], "wiki_title": None, "qid": None, "kind": "person", "english_ipa": None,
                         "english_respell": None, "native_lang": rec["lang"], "native_ipa": rec["ipa"],
                         "source": "say-my-name"})
    return rows


def clean_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """NFC-normalised, whitespace-collapsed rows; exact duplicates of (name, readings) dropped."""
    out, seen = [], set()
    for row in rows:
        row = {k: normalise(v) if isinstance(v, str) else v for k, v in row.items()}
        if not row["name"] or not (row["english_ipa"] or row["native_ipa"]) or not fold(row["name"]):
            continue
        key = (row["name"], row["english_ipa"], row["english_respell"], row["native_lang"], row["native_ipa"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out, len(rows) - len(out)


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def spelling_groups(names: list[str]) -> dict[str, str]:
    """Folded name -> group key (the smallest folded name of its group)."""
    folded = {fold(n) for n in names}
    uf = UnionFind()
    for f in folded:
        uf.find(f)
        for token in f.split(" "):
            if token != f and token in folded:
                uf.union(f, token)
    return {f: uf.find(f) for f in folded}


def bucket(key: str) -> str:
    h = int.from_bytes(hashlib.sha256(f"{SALT}:{key}".encode()).digest()[:8], "big") % 1000
    return next(split for split, upper in BUCKETS if h < upper)


def assign_splits(rows: list[dict], pinned_test: set[str], max_group_share: float) -> tuple[dict[str, str], dict]:
    """Folded name -> split. A pinned spelling always goes to test; the rest of an oversized group goes to train, any
    other group holding a pinned spelling to test as a whole. Returns the mapping and notes on forced assignments,
    with `pinned_in_oversized`, the pinned spellings split out of an oversized group (leaks() skips them)."""
    groups = spelling_groups([r["name"] for r in rows])
    size = collections.Counter(groups[fold(r["name"])] for r in rows)
    cap = max_group_share * len(rows)
    pinned = {groups[f] for f in pinned_test if f in groups}
    oversized = {key for key, n in size.items() if n > cap}
    group_split = {}
    for key in size:
        if key in oversized:
            group_split[key] = "train"
        elif key in pinned:
            group_split[key] = "test"
        else:
            group_split[key] = bucket(key)
    split_of = {f: "test" if f in pinned_test else group_split[key] for f, key in groups.items()}
    pinned_in_oversized = {f for f in pinned_test if groups.get(f) in oversized}
    notes = {
        "oversized_groups_to_train": [{"key": key, "rows": size[key]} for key in sorted(oversized)],
        "pinned_test_groups": len(pinned),
        "pinned_in_oversized": sorted(pinned_in_oversized),
        "pinned_in_oversized_rows": sum(1 for r in rows if fold(r["name"]) in pinned_in_oversized),
    }
    return split_of, notes


def leaks(split_rows: dict[str, list[dict]], exempt: frozenset[str] = frozenset()) -> list[str]:
    """Folded names, or words of multi-word names used as a whole name, that occur in more than one split. Rows whose
    folded name is in `exempt` (pinned spellings split out of an oversized group) are skipped."""
    where: dict[str, set[str]] = collections.defaultdict(set)
    whole = {fold(r["name"]) for rows in split_rows.values() for r in rows}
    for split, rows in split_rows.items():
        for r in rows:
            f = fold(r["name"])
            if f in exempt:
                continue
            where[f].add(split)
            for token in f.split(" "):
                if token in whole:
                    where[token].add(split)
    return sorted(k for k, v in where.items() if len(v) > 1)


def report(split_rows: dict[str, list[dict]], notes: dict, dropped_duplicates: int) -> dict:
    def summary(rows: list[dict]) -> dict:
        return {
            "rows": len(rows),
            "names": len({r["name"] for r in rows}),
            "by_source": dict(collections.Counter(r["source"] for r in rows).most_common()),
            "by_kind": dict(collections.Counter(r["kind"] for r in rows).most_common()),
            "native_lang_top20": dict(collections.Counter(r["native_lang"] for r in rows if r["native_lang"])
                                      .most_common(20)),
            "native_langs": len({r["native_lang"] for r in rows if r["native_lang"]}),
            "english_reading": sum(1 for r in rows if r["english_ipa"]),
            "english_respell": sum(1 for r in rows if r["english_respell"]),
            "native_reading": sum(1 for r in rows if r["native_ipa"]),
            "both_readings": sum(1 for r in rows if r["english_ipa"] and r["native_ipa"]),
        }

    every = [r for rows in split_rows.values() for r in rows]
    return {"all": summary(every), **{s: summary(split_rows[s]) for s in SPLITS},
            "dropped_exact_duplicates": dropped_duplicates, **notes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wiki", type=Path, default=Path("/home/ben/halo-logs/pron/dataset/wikipedia.jsonl"))
    ap.add_argument("--say-my-name", type=Path, default=Path("/home/ben/halo-logs/pron/names_ipa.tsv"))
    ap.add_argument("--pin-test", type=Path, default=Path("/home/ben/halo-logs/pron/check_set.jsonl"),
                    help="JSONL with a `name` per line whose spelling groups go to test (skipped if missing)")
    ap.add_argument("--max-group-share", type=float, default=0.005)
    ap.add_argument("--out", type=Path, default=Path("/home/ben/halo-logs/pron/dataset"))
    args = ap.parse_args()

    rows, dropped = clean_rows(load_wikipedia(args.wiki) + load_say_my_name(args.say_my_name))
    pinned: set[str] = set()
    if args.pin_test.exists():
        with args.pin_test.open(encoding="utf-8") as f:
            pinned = {fold(json.loads(line)["name"]) for line in f}
    split_of, notes = assign_splits(rows, pinned, args.max_group_share)
    groups = spelling_groups([r["name"] for r in rows])
    split_rows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for r in rows:
        f = fold(r["name"])
        split_rows[split_of[f]].append({**r, "group": groups[f]})
    leaked = leaks(split_rows, frozenset(notes["pinned_in_oversized"]))
    if leaked:
        raise SystemExit(f"spelling leak across splits: {leaked[:20]}")
    args.out.mkdir(parents=True, exist_ok=True)
    for split, srows in split_rows.items():
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in sorted(srows, key=lambda r: (r["group"], r["name"], r["source"])):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = report(split_rows, notes, dropped)
    (args.out / "splits_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
