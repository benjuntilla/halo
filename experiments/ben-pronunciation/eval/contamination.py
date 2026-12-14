"""Name overlap between a training set and held-out sets: exact, shared-token and near-duplicate spellings.

Spellings are folded (casefold, NFKD with combining marks dropped, ł/ø/đ/ı/ß and other whole letters folded) and
split into tokens on whitespace, hyphens and apostrophes. Three rules, each checked on its own:

  exact   the folded spellings are equal
  token   the two names share a folded token of TOKEN_MIN_CHARS (4) or more characters that is not in STOP_TOKENS
          ("Anna-Maria" and "Maria Rossi" share "maria"; "Saint-Denis" and "Saint-Malo" share only a stop token)
  near    the folded spellings are one edit apart (Levenshtein distance 1); names under 4 folded characters are
          not compared, since one edit turns any short name into another real one

data/make_sft.py drops every training row that any rule matches. A training row with no "name" (a general chat row,
data/make_mixed.py) is checked for a fourth rule instead:

  mention the words of a held-out name of 4 or more folded characters appear in sequence in the row's messages,
          diacritics folded and case kept ("Maria" matches "María's", not "maria" or "Mariana")

Run from the repo root to print the overlap of a training file with one or more held-out files (JSONL rows with a
"name" field, or a TSV with a "name" column):

  python3 experiments/ben-pronunciation/eval/contamination.py --train /home/ben/halo-logs/pron/sft/train.jsonl \
      /home/ben/halo-logs/pron/check_set.jsonl /home/ben/halo-logs/pron/test.tsv

or, with --token-frequency N and no --train, the N tokens of TOKEN_MIN_CHARS or more characters found in the most
distinct names of the given files, each marked when it is in STOP_TOKENS (how STOP_TOKENS was derived).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

# Letters NFKD leaves whole: a name spelled with them and one spelled without fold to the same key.
_FOLD_LETTERS = str.maketrans(
    {"ł": "l", "ø": "o", "đ": "d", "ð": "d", "ı": "i", "ß": "ss", "æ": "ae", "œ": "oe", "þ": "th"}
)
# Whitespace, ASCII and Unicode hyphens and dashes, and apostrophes (ASCII, curly, modifier letter, backtick).
_TOKEN_SEPARATORS = re.compile(r"[\s\-\u2010-\u2015'\u2018\u2019\u02bc`]+")
_WORD = re.compile(r"\w+")
# The mention rule keeps case, so it folds the capitals of those letters too.
_FOLD_LETTERS_CASED = {
    **_FOLD_LETTERS,
    **str.maketrans({"Ł": "L", "Ø": "O", "Đ": "D", "Ð": "D", "Æ": "AE", "Œ": "OE", "Þ": "TH"}),
}
NEAR_MIN_CHARS = 4
# The token rule skips tokens under this many folded characters: articles and prepositions (a, de, la, del, van,
# von, der, sur, san) chain unrelated multi-word place names, as do short name parts (Arabic عبد).
TOKEN_MIN_CHARS = 4
# Function words and honorifics of TOKEN_MIN_CHARS or more folded characters, which the token rule skips. Derived
# from --token-frequency over the merged dataset's four splits (146,901 distinct names): the function words and
# honorifics among the tokens found in 2 or more names, folded as fold() folds them ("près" -> "pres").
STOP_TOKENS = frozenset(
    {
        # Saint titles, the most frequent token of all ("saint" is in 4,075 names)
        *("saint", "sainte", "saints", "sant", "santa", "santo", "santi", "sankt", "sint"),
        *("sveti", "sveta", "sveto", "svetega", "svaty", "szent", "swiety", "swieta", "swietej", "beata"),
        # "Our Lady": Notre-Dame, Nossa Senhora
        *("notre", "dame", "nossa", "senhora", "dona"),
        # Prepositions and contracted articles
        *("sous", "pres", "entre", "upon", "over", "under", "unter", "bajo", "della", "delle", "degli", "dels"),
        # Religious, noble and military titles
        *("pere", "mere", "frere", "abbe", "fray", "padre", "madre", "eveque", "cardinal", "apostol"),
        *("comte", "comtesse", "baron", "prince", "infante", "herzog", "graf", "furst", "konig", "koenig", "kaiser"),
        *("madame", "monsieur", "general", "colonel", "marechal"),
    }
)
RULES = ("exact", "token", "near")


def fold(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name.casefold())
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(stripped.translate(_FOLD_LETTERS).split())


def name_tokens(name: str) -> set[str]:
    return {t for t in _TOKEN_SEPARATORS.split(fold(name)) if t}


def match_tokens(name: str) -> set[str]:
    """The tokens the token rule compares: TOKEN_MIN_CHARS or more folded characters, not in STOP_TOKENS."""
    return {t for t in name_tokens(name) if len(t) >= TOKEN_MIN_CHARS and t not in STOP_TOKENS}


def token_name_counts(names: Iterable[str]) -> Counter[str]:
    """Distinct names per token of TOKEN_MIN_CHARS or more folded characters, stop tokens included."""
    counts: Counter[str] = Counter()
    for name in set(names):
        counts.update(t for t in name_tokens(name) if len(t) >= TOKEN_MIN_CHARS)
    return counts


def within_one_edit(a: str, b: str) -> bool:
    """Levenshtein distance of a and b is at most 1."""
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :]
    return a[i:] == b[i + 1 :]


def _one_deletions(s: str) -> set[str]:
    return {s[:i] + s[i + 1 :] for i in range(len(s))}


class HeldOutNames:
    """Index of held-out names for the exact, token and near rules; every lookup returns the held-out name hit."""

    def __init__(self, names: Iterable[str]) -> None:
        self.by_spelling: dict[str, str] = {}
        self.by_token: dict[str, str] = {}
        # A one-edit neighbour shares the full spelling or a one-character deletion with it; candidates are verified.
        self._near_candidates: dict[str, set[str]] = defaultdict(set)
        for name in names:
            key = fold(name)
            if not key:
                continue
            self.by_spelling.setdefault(key, name)
            for token in match_tokens(name):
                self.by_token.setdefault(token, name)
            if len(key) >= NEAR_MIN_CHARS:
                for variant in _one_deletions(key) | {key}:
                    self._near_candidates[variant].add(key)

    def exact(self, name: str) -> str | None:
        return self.by_spelling.get(fold(name))

    def shared_token(self, name: str) -> tuple[str, str] | None:
        """(token, held-out name) for the first shared match token in sorted order, else None."""
        for token in sorted(match_tokens(name)):
            if token in self.by_token:
                return token, self.by_token[token]
        return None

    def near(self, name: str) -> str | None:
        """A held-out name whose folded spelling is exactly one edit from this one's, else None."""
        key = fold(name)
        if len(key) < NEAR_MIN_CHARS:
            return None
        candidates: set[str] = set()
        for variant in _one_deletions(key) | {key}:
            candidates |= self._near_candidates.get(variant, set())
        hits = sorted(c for c in candidates if c != key and within_one_edit(c, key))
        return self.by_spelling[hits[0]] if hits else None

    def match(self, name: str) -> str | None:
        """The first rule in RULES that matches, else None."""
        if self.exact(name) is not None:
            return "exact"
        if self.shared_token(name) is not None:
            return "token"
        if self.near(name) is not None:
            return "near"
        return None


def mention_words(text: str) -> list[str]:
    """The words of free text or of a name for the mention rule: diacritics and whole letters folded, case kept."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return _WORD.findall(stripped.translate(_FOLD_LETTERS_CASED))


class NameMentions:
    """Held-out names of NEAR_MIN_CHARS or more folded characters, found as word sequences in free text."""

    def __init__(self, names: Iterable[str]) -> None:
        self._by_first_word: dict[str, set[tuple[tuple[str, ...], str]]] = defaultdict(set)
        for name in names:
            words = tuple(mention_words(name))
            if words and len(fold(name)) >= NEAR_MIN_CHARS:
                self._by_first_word[words[0]].add((words, name))

    def find_all(self, text: str) -> set[str]:
        words = mention_words(text)
        found = set()
        for i, word in enumerate(words):
            for sequence, name in self._by_first_word.get(word, ()):
                if tuple(words[i : i + len(sequence)]) == sequence:
                    found.add(name)
        return found


def row_text(row: dict) -> str:
    return "\n".join(m["content"] for m in row["messages"])


def read_training_rows(path: Path) -> tuple[list[str], list[str]]:
    """(names, texts): the "name" of every name row, and the message text of every JSONL row without one."""
    if path.suffix == ".tsv":
        return read_names(path), []
    names, texts = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if "name" in row:
                    names.append(row["name"])
                else:
                    texts.append(row_text(row))
    return names, texts


def read_names(path: Path) -> list[str]:
    """The "name" of every row of a JSONL file, or the "name" column of a TSV."""
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".tsv":
            return [r["name"] for r in csv.DictReader(f, delimiter="\t")]
        if path.suffix == ".jsonl":
            return [json.loads(line)["name"] for line in f if line.strip()]
    raise ValueError(f"{path}: expected a .jsonl with a 'name' field or a .tsv with a 'name' column")


def overlap(train_names: list[str], held_out_names: list[str], n_examples: int = 5) -> dict:
    """Per rule: training rows and held-out names that match, with examples "train name ~ held-out name"."""
    held_out = HeldOutNames(held_out_names)
    train_index = HeldOutNames(train_names)
    report: dict = {"train_rows": len(train_names), "held_out_names": len(held_out_names)}
    for rule in RULES:
        examples: list[str] = []
        train_hits = 0
        for name in train_names:
            hit = _rule_hit(held_out, rule, name)
            if hit is None:
                continue
            train_hits += 1
            if len(examples) < n_examples:
                examples.append(f"{name} ~ {hit}")
        held_out_hits = sum(_rule_hit(train_index, rule, name) is not None for name in held_out_names)
        report[rule] = {"train_rows": train_hits, "held_out_names": held_out_hits, "examples": examples}
    report["any"] = {
        "train_rows": sum(held_out.match(n) is not None for n in train_names),
        "held_out_names": sum(train_index.match(n) is not None for n in held_out_names),
    }
    return report


def mention_overlap(texts: list[str], held_out_names: list[str], n_examples: int = 5) -> dict:
    """Text rows that mention a held-out name, and the held-out names mentioned, with examples."""
    mentions = NameMentions(held_out_names)
    rows_hit, names_hit, examples = 0, set(), []
    for i, text in enumerate(texts):
        found = mentions.find_all(text)
        if found:
            rows_hit += 1
            names_hit |= found
            if len(examples) < n_examples:
                examples.append(f"row {i} ~ {', '.join(sorted(found))}")
    return {"text_rows": len(texts), "train_rows": rows_hit, "held_out_names": len(names_hit), "examples": examples}


def _rule_hit(index: HeldOutNames, rule: str, name: str) -> str | None:
    if rule == "exact":
        return index.exact(name)
    if rule == "token":
        shared = index.shared_token(name)
        return None if shared is None else f"{shared[1]} (token '{shared[0]}')"
    return index.near(name)


def render_report(train_path: Path, eval_path: Path, report: dict) -> str:
    lines = [
        f"### {train_path.name} vs {eval_path.name}",
        "",
        f"{report['train_rows']} training rows, {report['held_out_names']} held-out names.",
        "",
        "| Rule | Training rows matched | Held-out names matched | Examples (training ~ held-out) |",
        "|---|---|---|---|",
    ]
    for rule in RULES:
        r = report[rule]
        lines.append(f"| {rule} | {r['train_rows']} | {r['held_out_names']} | {'; '.join(r['examples'])} |")
    lines.append(f"| any | {report['any']['train_rows']} | {report['any']['held_out_names']} | |")
    return "\n".join(lines)


def render_mention_report(train_path: Path, eval_path: Path, report: dict) -> str:
    return "\n".join(
        [
            f"### {train_path.name} (rows without a name) vs {eval_path.name}",
            "",
            f"{report['text_rows']} text rows.",
            "",
            "| Rule | Training rows matched | Held-out names matched | Examples (training ~ held-out) |",
            "|---|---|---|---|",
            f"| mention | {report['train_rows']} | {report['held_out_names']} | {'; '.join(report['examples'])} |",
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", type=Path, help="training JSONL (data/make_sft.py or data/make_mixed.py rows) or TSV")
    p.add_argument("held_out", type=Path, nargs="+", help="held-out JSONL or TSV files (check set, test split, fresh)")
    p.add_argument("--examples", type=int, default=5, help="examples per rule")
    p.add_argument(
        "--token-frequency",
        type=int,
        default=0,
        metavar="N",
        help="instead of an overlap report: the N tokens in the most distinct names of the files, stop tokens marked",
    )
    args = p.parse_args()
    if args.token_frequency:
        counts = token_name_counts(name for path in args.held_out for name in read_names(path))
        for token, n in counts.most_common(args.token_frequency):
            print(f"{n}\t{token}" + ("\tstop" if token in STOP_TOKENS else ""))
        return
    if args.train is None:
        p.error("--train is required without --token-frequency")
    train_names, train_texts = read_training_rows(args.train)
    for path in args.held_out:
        held_out_names = read_names(path)
        if train_names:
            print(render_report(args.train, path, overlap(train_names, held_out_names, args.examples)))
            print()
        if train_texts:
            report = mention_overlap(train_texts, held_out_names, args.examples)
            print(render_mention_report(args.train, path, report))
            print()


if __name__ == "__main__":
    main()
