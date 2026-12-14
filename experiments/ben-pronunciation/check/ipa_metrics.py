"""IPA scoring for the pronunciation Day-1 check: phone segmentation, normalization, PER, exact match.

Two views, as the brief asks:
  strict    - the IPA as written, minus whitespace;
  agnostic  - drops stress, syllable dots and tie bars, and folds a few equivalent spellings, because
              say-my-name's conventions differ by language (French/Vietnamese carry no stress marks, an
              affricate with or without a tie bar moved one name's error rate by 0.25 in the author's tests).
"""

from __future__ import annotations

import unicodedata

# Symbols that modify the preceding phone rather than start a new one.
_MODIFIERS = set("ːˑʰʲʷˠˤⁿˡʼ̥̩̯̪̺̻̹̜̟̠̃̊̈̽̚˞")
_STRESS = set("ˈˌ'")
_DROP_AGNOSTIC = _STRESS | set(".͜͡‿|‖")
_FOLD_AGNOSTIC = {"g": "ɡ", "ʦ": "ts", "ʣ": "dz", "ʧ": "tʃ", "ʤ": "dʒ", "ɚ": "ər", "ɝ": "ɜr", ":": "ː"}


def normalize(ipa: str, agnostic: bool) -> str:
    s = unicodedata.normalize("NFD", ipa.strip().strip("/[]"))
    s = "".join(ch for ch in s if not ch.isspace())
    if agnostic:
        s = "".join(ch for ch in s if ch not in _DROP_AGNOSTIC)
        for a, b in _FOLD_AGNOSTIC.items():
            s = s.replace(a, b)
    return s


def segment(ipa: str) -> list[str]:
    """Split into phones: a base symbol plus its combining marks and modifier letters; tie bars join."""
    phones: list[str] = []
    join_next = False
    for ch in ipa:
        if ch in _STRESS:
            phones.append(ch)
            continue
        if ch in "͜͡":
            if phones:
                phones[-1] += ch
            join_next = True
            continue
        if phones and (unicodedata.combining(ch) or ch in _MODIFIERS or join_next):
            phones[-1] += ch
            join_next = False
            continue
        phones.append(ch)
    return phones


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Levenshtein distance of two sequences (phones, or the characters of two strings)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(pred: str | None, gold: str, agnostic: bool) -> tuple[float, bool]:
    """(phone error rate, exact match). A missing prediction scores PER 1.0."""
    ref = segment(normalize(gold, agnostic))
    if not pred:
        return 1.0, False
    hyp = segment(normalize(pred, agnostic))
    return edit_distance(hyp, ref) / max(1, len(ref)), hyp == ref
