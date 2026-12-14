"""English IPA (Wikipedia's {{IPAc-en}} notation) to Wikipedia's pronunciation respelling (Help:Pronunciation respelling
key): syllables joined by '-', stressed syllables in CAPS, each phoneme spelled as the key spells it.

  respell("kæˈbiːlə") == "kab-EE-lə"        respell("ˈsiːkəˌteɪ əˈliːn") == "SEE-kə-TAY ə-LEEN"

Syllables: a stress mark or '.' starts a syllable; elsewhere a consonant cluster between two vowels splits before its
longest legal English onset. Then, as the key's note on checked vowels says, a checked vowel (/æ ɛ ɪ ɒ ʌ ʊ/) that
would end a syllable takes the next consonant into its own syllable ("kab-EE"), except a voiceless plosive before a
stressed vowel or an /s/ + consonant onset ("ta-TOO", "fruh-STRAY"); a checked vowel left open is spelled 'eh', 'ih'
or 'uh'. Stress: syllables after 'ˈ' are capitalised, and after 'ˌ' too when `secondary_caps` (the key capitalises
both: "prə-NUN-see-AY-shən"). A transcription with no stress mark and one word stresses its first syllable.
Parenthesised optional sounds keep their parentheses: "bəˈ(h)iːə" -> "bə-(H)EE-ə".

  python3 data/respell.py --validate /home/ben/halo-logs/pron/dataset_v21    # exact match and CER on gold respellings
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "check"))
from ipa_metrics import edit_distance  # noqa: E402

# Nuclei, longest first. The r-coloured ones (ɛər, ɑːr, ...) take their r even before a vowel ("bɑːrˈbɛərə" ->
# "bar-BAIR-ə"); 'ər' only before a consonant or the word end. 'J' marks a /ju/ nucleus (see _J_NUCLEI).
VOWELS: dict[str, str] = {
    "aɪər": "ire",
    "aʊər": "our",
    "ɔɪər": "oir",
    "jʊər": "Jure",
    "ɛər": "air",
    "ɪər": "eer",
    "ʊər": "oor",
    "ɜːr": "ur",
    "ɔːr": "or",
    "ɑːr": "ar",
    "ər": "ər",
    "juː": "Jew",
    "ju": "Jew",
    "jʊ": "Juu",
    "aɪ": "y",
    "aʊ": "ow",
    "ɔɪ": "oy",
    "eɪ": "ay",
    "oʊ": "oh",
    "iː": "ee",
    "uː": "oo",
    "ɑː": "ah",
    "ɔː": "aw",
    "ɜː": "ur",
    "aː": "ah",
    "ɒ̃": "on",
    "ɔ̃": "on",
    "ɑ̃": "ahn",
    "æ̃": "an",
    "ɛ̃": "an",
    "i": "ee",
    "u": "oo",
    "æ": "a",
    "ɛ": "e",
    "ɪ": "i",
    "ɒ": "o",
    "ʌ": "u",
    "ʊ": "uu",
    "ə": "ə",
    "e": "e",
    "o": "oh",
    "a": "a",
    "ɔ": "aw",
    "ɑ": "ah",
}
# /ju/ nuclei: 'ew' / 'ure' after a consonant of the same syllable, else 'yoo' / 'yoor' / 'yuu'.
_J_NUCLEI = {"Jew": ("ew", "yoo"), "Jure": ("ure", "yoor"), "Juu": ("yuu", "yuu")}
CHECKED = {"æ", "ɛ", "ɪ", "ɒ", "ʌ", "ʊ"}
# A checked vowel before an r of its own syllable ("ˈmærənɪs" -> "MARR-ə-niss").
CHECKED_R = {"æ": "arr", "ɛ": "err", "ɪ": "irr", "ɒ": "orr", "ʌ": "urr", "ʊ": "uurr"}
# A checked vowel ending a syllable ("eh" and "ih" where 'e' and 'i' would read as other sounds; "uh" always).
CHECKED_OPEN = {"ɛ": "eh", "ɪ": "ih", "ʌ": "uh"}
CONSONANTS: dict[str, str] = {
    "tʃ": "ch",
    "dʒ": "j",
    "hw": "wh",
    "b": "b",
    "d": "d",
    "ð": "dh",
    "f": "f",
    "ɡ": "g",
    "h": "h",
    "k": "k",
    "x": "kh",
    "l": "l",
    "m": "m",
    "n": "n",
    "ŋ": "ng",
    "p": "p",
    "r": "r",
    "s": "s",
    "ʃ": "sh",
    "t": "t",
    "θ": "th",
    "v": "v",
    "w": "w",
    "j": "y",
    "z": "z",
    "ʒ": "zh",
}
_NORMALISE = {"g": "ɡ", "ɹ": "r", "ɫ": "l", "ɝ": "ɜːr", "ɚ": "ər", "ɐ": "ə", "ᵻ": "ɪ", "ᵿ": "ʊ", "ɨ": "ɪ",
              "ɵ": "oʊ", "\u0361": "", "\u035c": "", "ʔ": "", "ˑ": "", "‿": " ", "-": " "}
# Two- and three-consonant English onsets (single consonants other than /ŋ/ are all legal).
LEGAL_ONSETS = {
    *(("p", c) for c in "lrj"), *(("b", c) for c in "lrj"), *(("t", c) for c in "rwj"), *(("d", c) for c in "rwj"),
    *(("k", c) for c in "lrwj"), *(("ɡ", c) for c in "lrwj"), *(("f", c) for c in "lrj"), ("θ", "r"), ("θ", "w"),
    ("ʃ", "r"), ("v", "j"), ("m", "j"), ("n", "j"), ("h", "j"), ("l", "j"), ("s", "j"),
    *(("s", c) for c in ("p", "t", "k", "m", "n", "l", "w", "f")),
    ("s", "p", "l"), ("s", "p", "r"), ("s", "t", "r"), ("s", "k", "r"), ("s", "k", "w"), ("s", "k", "l"),
}
STRESS = {"ˈ": 2, "ˌ": 1}
_BY_LENGTH = {True: sorted(VOWELS, key=len, reverse=True), False: sorted(CONSONANTS, key=len, reverse=True)}


@dataclass
class Phone:
    ipa: str  # a VOWELS or CONSONANTS key
    vowel: bool
    optional: bool = False


@dataclass
class Syllable:
    stress: int = 0  # 2 primary, 1 secondary, 0 none
    explicit: bool = False  # started by a stress mark or '.'
    onset: list[Phone] = field(default_factory=list)
    nucleus: Phone | None = None
    coda: list[Phone] = field(default_factory=list)


def normalise(ipa: str) -> str:
    s = unicodedata.normalize("NFC", ipa)
    for a, b in _NORMALISE.items():
        s = s.replace(a, b)
    s = s.replace("ːː", "ː")
    return " ".join(s.split())


def _tokens(word: str) -> list[Phone | str]:
    """Phones of one word, with stress marks and '.' kept as str markers. Unknown symbols are dropped."""
    out: list[Phone | str] = []
    optional = False
    i = 0
    while i < len(word):
        c = word[i]
        if c in "()":
            optional = c == "("
            i += 1
            continue
        if c in STRESS or c == ".":
            out.append(c)
            i += 1
            continue
        for is_vowel in (True, False):
            # 'ər' only when no vowel follows the r; before a vowel the r starts the next syllable.
            match = next(
                (k for k in _BY_LENGTH[is_vowel] if word.startswith(k, i)
                 and not (k == "ər" and _vowel_at(word, i + 2))),
                None,
            )
            if match is not None:
                out.append(Phone(match, is_vowel, optional))
                i += len(match)
                break
        else:
            i += 1  # unknown symbol (length mark on a consonant, diacritic)
    return out


def _vowel_at(word: str, i: int) -> bool:
    return any(word.startswith(v, i) for v in VOWELS)


def syllabify(word: str) -> list[Syllable]:
    sylls: list[Syllable] = []
    pending: list[Phone] = []  # consonants since the last nucleus
    marker: tuple[int, bool] | None = None
    for tok in _tokens(word):
        if isinstance(tok, str):
            if sylls:
                sylls[-1].coda.extend(pending)
                pending = []
            marker = (STRESS.get(tok, 0), True)
            continue
        if not tok.vowel:
            pending.append(tok)
            continue
        syl = Syllable(stress=marker[0] if marker else 0, explicit=marker is not None)
        if sylls and marker is None:
            split = _onset_start(pending)
            sylls[-1].coda.extend(pending[:split])
            pending = pending[split:]
        syl.onset, syl.nucleus = pending, tok
        pending, marker = [], None
        sylls.append(syl)
    if sylls:
        sylls[-1].coda.extend(pending)
    elif pending:
        sylls.append(Syllable(onset=pending))
    return sylls


def _onset_start(cluster: list[Phone]) -> int:
    """Index where the longest legal onset of a medial consonant cluster starts."""
    for start in range(len(cluster)):
        onset = tuple(p.ipa for p in cluster[start:])
        if len(onset) == 1 and onset[0] != "ŋ" or onset in LEGAL_ONSETS:
            return start
    return len(cluster)


def _attract(sylls: list[Syllable]) -> None:
    """A checked vowel ending a syllable takes the next syllable's first consonant, except, before a stressed vowel,
    a voiceless plosive and the /s/ of an /s/ + consonant onset."""
    for a, b in zip(sylls, sylls[1:], strict=False):
        if a.nucleus is None or a.nucleus.ipa not in CHECKED or a.coda or not b.onset:
            continue
        first = b.onset[0].ipa
        if b.stress and (first in ("p", "t", "k") or first == "s" and len(b.onset) > 1):
            continue
        a.coda.append(b.onset.pop(0))


def _spell_consonant(p: Phone, after_vowel: bool, nxt: Phone | None, next_letter: str) -> str:
    if p.ipa == "tʃ" and after_vowel:
        s = "tch"
    elif p.ipa == "ŋ" and nxt is not None and nxt.ipa == "k":
        s = "n"
    elif p.ipa == "ɡ" and next_letter[:1].lower() in ("e", "i", "y"):
        s = "gh"
    else:
        s = CONSONANTS[p.ipa]
    return f"({s})" if p.optional else s


def _spell(syl: Syllable) -> str:
    nucleus = syl.nucleus
    coda = list(syl.coda)
    if nucleus is None:
        vowel = ""
    elif nucleus.ipa in CHECKED and coda and coda[0].ipa == "r":
        vowel = CHECKED_R[nucleus.ipa]
        coda.pop(0)
    elif nucleus.ipa in CHECKED and not coda:
        vowel = CHECKED_OPEN.get(nucleus.ipa, VOWELS[nucleus.ipa])
    elif VOWELS[nucleus.ipa] in _J_NUCLEI:
        after_consonant, alone = _J_NUCLEI[VOWELS[nucleus.ipa]]
        vowel = after_consonant if syl.onset else alone
    elif nucleus.ipa == "aɪ":
        vowel = "eye" if not syl.onset or syl.onset[-1].ipa == "j" else "y"
    else:
        vowel = VOWELS[nucleus.ipa]
    if nucleus is not None and nucleus.optional:
        vowel = f"({vowel})"
    onset = ""
    for i, p in enumerate(syl.onset):
        nxt = syl.onset[i + 1] if i + 1 < len(syl.onset) else None
        following = CONSONANTS[nxt.ipa] if nxt else vowel.strip("()")
        onset += _spell_consonant(p, False, nxt, following)
    tail = ""
    for i, p in enumerate(coda):
        nxt = coda[i + 1] if i + 1 < len(coda) else None
        letter = _spell_consonant(p, i == 0, nxt, CONSONANTS[nxt.ipa] if nxt else "")
        # /s/ right after the vowel at the end of a syllable: 'ss', so it does not read as /z/ ("ice" -> "EYESS").
        if p.ipa == "s" and i == 0 and len(coda) == 1 and not p.optional:
            letter = "ss"
        tail += letter
    if nucleus is not None and nucleus.ipa == "aɪ" and vowel == "y" and coda:
        tail += "e"  # 'y' between consonants: "tight" -> "TYTE"
    return onset + vowel + tail


def respell(ipa: str, secondary_caps: bool = True) -> str:
    """The Wikipedia respelling of one English IPA transcription."""
    words = [syllabify(w) for w in normalise(ipa).split(" ")]
    words = [w for w in words if w]
    any_stress = any(s.stress for w in words for s in w)
    out = []
    for sylls in words:
        _attract(sylls)
        if not any_stress and len(words) == 1:
            sylls[0].stress = 2
        parts = []
        for syl in sylls:
            text = _spell(syl)
            caps = syl.stress == 2 or (secondary_caps and syl.stress == 1)
            parts.append(text.upper().replace("Ə", "ə") if caps else text)
        out.append("-".join(p for p in parts if p))
    return " ".join(out)


def first_alternative(gold: str) -> str:
    """The first of a respelling's comma-separated alternatives ("koh-CHEL-ə, KOH-ə-" -> "koh-CHEL-ə")."""
    return gold.split(",")[0].strip()


def validate(rows: list[dict], secondary_caps: bool = True) -> dict:
    """Exact match and character error rate (case kept, as eval/run_eval.py scores respellings; per-row CER capped at
    1) of respell(english_ipa) against the first alternative of each row's gold respelling."""
    exact, cers, edits, chars = 0, [], 0, 0
    for r in rows:
        ref = first_alternative(r["english_respell"])
        hyp = respell(r["english_ipa"], secondary_caps)
        d = edit_distance(hyp, ref)
        exact += hyp == ref
        cers.append(min(1.0, d / max(1, len(ref))))
        edits += d
        chars += len(ref)
    n = len(rows)
    return {"rows": n, "exact": exact / n, "cer_mean": sum(cers) / n, "cer_micro": edits / chars,
            "exact_casefold": sum(respell(r["english_ipa"], secondary_caps).casefold()
                                  == first_alternative(r["english_respell"]).casefold() for r in rows) / n}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--validate", type=Path, help="merged-dataset directory (train/dev/test/fresh_pool.jsonl)")
    p.add_argument("--examples", type=int, default=0, help="print this many wrong respellings of the held-out rows")
    p.add_argument("ipa", nargs="*", help="IPA transcriptions to respell")
    args = p.parse_args()
    for ipa in args.ipa:
        print(f"{ipa}\t{respell(ipa)}")
    if not args.validate:
        return
    report = {}
    groups = {"tuning (train split)": ["train"], "validation (dev, test, fresh_pool)": ["dev", "test", "fresh_pool"]}
    held_out: list[dict] = []
    for label, splits in groups.items():
        rows = [json.loads(line) for s in splits for line in (args.validate / f"{s}.jsonl").open(encoding="utf-8")]
        rows = [r for r in rows if r.get("english_ipa") and r.get("english_respell")]
        report[label] = {"primary and secondary caps": validate(rows), "primary caps only": validate(rows, False)}
        if label.startswith("validation"):
            held_out = rows
    print(json.dumps(report, indent=2))
    wrong = [r for r in held_out if respell(r["english_ipa"]) != first_alternative(r["english_respell"])]
    for r in wrong[: args.examples]:
        print(f"{r['english_ipa']}\t{respell(r['english_ipa'])}\t{r['english_respell']}")


if __name__ == "__main__":
    main()
