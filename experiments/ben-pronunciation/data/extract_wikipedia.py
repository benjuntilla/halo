"""Name pronunciations from the leads of English Wikipedia articles about people and places.

Stages (each resumable from the cache under --cache):

  titles   list every article (namespace 0) that transcludes {{IPAc-en}} or {{IPA}} -> titles.json
  fetch    lead section (rvsection=0) and Wikidata item of 50 titles per request -> leads/NNNNN.json.gz
  extract  keep the pronunciation templates that apply to the subject's name in the first sentence, classify
           the article through Wikidata (person = P31 Q5; place = has P625) -> wikipedia.jsonl

  python3 extract_wikipedia.py all --out /home/ben/halo-logs/pron/dataset/wikipedia.jsonl --max-minutes 120

What counts as "the subject's name": the first bold run ('''...''') of the lead outside templates, tables and
links. The pronunciation templates considered are those inside the footnotes ({{efn}} and kin) directly after it
and inside the parenthetical directly after it, up to the next bold run. See DATASET.md for the full rules.
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import html
import json
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lang_codes import to_iso639_1  # noqa: E402

UA = "halo-pronunciation/0.1 (ben@benjuntilla.com)"
API = "https://en.wikipedia.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
TEMPLATES = ("Template:IPAc-en", "Template:IPA")
BATCH = 50


# --------------------------------------------------------------------------------------------------------------
# Network


class RateLimiter:
    """At most `rate` request starts per second across threads."""

    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / rate
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_at)
            self.next_at = at + self.interval
        if at > now:
            time.sleep(at - now)


LIMITER = RateLimiter(4.0)


def _get(url: str, params: dict[str, str], accept: str = "application/json") -> dict:
    req = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": UA, "Accept": accept, "Accept-Encoding": "gzip"},
    )
    for attempt in range(8):
        LIMITER.wait()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            data = json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as err:
            if attempt == 7:
                raise
            retry = err.headers.get("Retry-After") if err.headers else None
            time.sleep(float(retry) if retry and retry.isdigit() else 2 ** attempt)
            continue
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2 ** attempt)
            continue
        if isinstance(data, dict) and data.get("error", {}).get("code") == "maxlag":
            time.sleep(5 + attempt)
            continue
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(f"API error: {data['error']}")
        return data
    raise RuntimeError(f"gave up on {url}")


def list_titles(cache: Path) -> list[str]:
    path = cache / "titles.json"
    if path.exists():
        return json.loads(path.read_text())
    titles: set[str] = set()
    for template in TEMPLATES:
        params = {"action": "query", "list": "embeddedin", "eititle": template, "einamespace": "0",
                  "eilimit": "500", "format": "json", "formatversion": "2", "maxlag": "5"}
        while True:
            data = _get(API, params)
            titles.update(p["title"] for p in data["query"]["embeddedin"])
            if "continue" not in data:
                break
            params.update(data["continue"])
        print(f"{template}: {len(titles)} titles so far", flush=True)
    out = sorted(titles)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False))
    return out


def fetch_batch(titles: list[str]) -> dict[str, dict]:
    """Lead wikitext and Wikidata item of up to 50 titles. Follows rvcontinue when the response is cut."""
    out: dict[str, dict] = {}
    params = {"action": "query", "prop": "revisions|pageprops", "rvprop": "content", "rvslots": "main",
              "rvsection": "0", "ppprop": "wikibase_item", "titles": "|".join(titles), "format": "json",
              "formatversion": "2", "maxlag": "5"}
    while True:
        data = _get(API, params)
        for page in data.get("query", {}).get("pages", []):
            entry = out.setdefault(page["title"], {"qid": None, "lead": None})
            qid = page.get("pageprops", {}).get("wikibase_item")
            if qid:
                entry["qid"] = qid
            revs = page.get("revisions")
            if revs:
                entry["lead"] = revs[0]["slots"]["main"].get("content")
        if "continue" not in data:
            return out
        params.update(data["continue"])


def fetch_all(cache: Path, titles: list[str], max_minutes: float, workers: int) -> int:
    leads = cache / "leads"
    leads.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(0, len(titles), BATCH) if not (leads / f"{i // BATCH:05d}.json.gz").exists()]
    deadline = time.monotonic() + 60 * max_minutes
    done = 0
    lock = threading.Lock()

    def work(i: int) -> None:
        nonlocal done
        if time.monotonic() > deadline:
            return
        out = fetch_batch(titles[i : i + BATCH])
        path = leads / f"{i // BATCH:05d}.json.gz"
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        tmp.rename(path)
        with lock:
            done += 1
            if done % 50 == 0:
                print(f"fetched {done}/{len(todo)} batches", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    remaining = sum(1 for i in range(0, len(titles), BATCH) if not (leads / f"{i // BATCH:05d}.json.gz").exists())
    print(f"fetch: {done} new batches, {remaining} batches still missing", flush=True)
    return remaining


def classify(cache: Path, qids: list[str]) -> dict[str, tuple[bool, bool]]:
    """qid -> (is human, has coordinates), cached in classify.json."""
    path = cache / "classify.json"
    known: dict[str, list[bool]] = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted({q for q in qids if q not in known})
    for n, i in enumerate(range(0, len(todo), 200)):
        chunk = todo[i : i + 200]
        values = " ".join(f"wd:{q}" for q in chunk)
        query = (f"SELECT ?i ?human ?place WHERE {{ VALUES ?i {{ {values} }} "
                 f"BIND(EXISTS {{ ?i wdt:P31 wd:Q5 }} AS ?human) BIND(EXISTS {{ ?i wdt:P625 ?c }} AS ?place) }}")
        data = _get(SPARQL, {"query": query}, accept="application/sparql-results+json")
        for q in chunk:
            known.setdefault(q, [False, False])
        for b in data["results"]["bindings"]:
            known[b["i"]["value"].rsplit("/", 1)[-1]] = [b["human"]["value"] == "true", b["place"]["value"] == "true"]
        if n % 20 == 19:
            path.write_text(json.dumps(known))
            print(f"classified {i + len(chunk)}/{len(todo)}", flush=True)
    path.write_text(json.dumps(known))
    return {q: (v[0], v[1]) for q, v in known.items()}


# --------------------------------------------------------------------------------------------------------------
# {{IPAc-en}} and {{respell}}

# Module:IPAc-en/phonemes (as of 2026-12-08): rendered label -> the parameter codes that produce it. Every entry is a
# phoneme, stress or syllable mark and is appended to the transcription as its label.
_IPAC_EN_LABELS = {
    "b": ["b"],
    "d": ["d"],
    "dj": ["dj", "dy", "dʲ"],
    "dʒ": ["dʒ", "dZ", "ʤ"],
    "ð": ["ð", "D"],
    "f": ["f"],
    "ɡ": ["ɡ", "g"],
    "h": ["h"],
    "hw": ["hw", "ʍ"],
    "j": ["j", "y"],
    "k": ["k"],
    "l": ["l"],
    "lj": ["lj", "ly", "lʲ"],
    "m": ["m"],
    "n": ["n"],
    "nj": ["nj", "ny", "nʲ"],
    "ŋ": ["ŋ", "N", "ng"],
    "p": ["p"],
    "r": ["r", "ɹ", "ɻ"],
    "s": ["s"],
    "sj": ["sj", "sy", "sʲ"],
    "ʃ": ["ʃ", "S", "sh"],
    "t": ["t"],
    "tj": ["tj", "ty", "tʲ"],
    "tʃ": ["tʃ", "tS", "ʧ", "ch"],
    "θ": ["θ", "T"],
    "θj": ["θj", "θy", "θʲ"],
    "v": ["v"],
    "w": ["w"],
    "z": ["z"],
    "zj": ["zj", "zy", "zʲ"],
    "ʒ": ["ʒ", "Z", "zh"],
    "ɑː": ["ɑː", "A:", "ɑ:", "aː", "a:"],
    "ɑːr": ["ɑːr", "ɑɹ", "aːr", "a:r", "ɑ:r", "ɑr"],
    "ɒ": ["ɒ", "Q"],
    "ɒr": ["ɒr", "Qr"],
    "æ": ["æ", "ae", "{"],
    "ær": ["ær", "aer", "&r", "æɹ"],
    "aɪ": ["aɪ", "ai", "aI"],
    "aɪər": ["aɪər", "aɪr", "aIr", "aɪə"],
    "aʊ": ["aʊ", "au", "aU"],
    "aʊər": ["aʊər", "aʊr", "aUr", "aʊə", "aur"],
    "ɛ": ["ɛ", "E"],
    "ɛr": ["ɛr", "Er"],
    "eɪ": ["eɪ", "ei", "eI", "eː", "e:"],
    "ɛər": ["ɛər", "eir", "eIr", "e@r", "E@r", "ɛɪɹ", "eɪr", "eːr", "e:r", "ɛəɹ", "ɛə", "ɛːr", "ɛ:r", "ɛː", "ɛ:", "E:", "E:r"],
    "ɛəˈr": ["ɛəˈr", "ɛə'r", "eəˈr", "eə'r", "e@'r", "E@'r", "ɛːˈr", "E:'r"],
    "ɛəˌr": ["ɛəˌr", "ɛə,r", "eəˌr", "eə,r", "E@,r", "E@%r", "e@,r", "e@%r", "ɛːˌr", "E:,r", "E:%r"],
    "ɪ": ["ɪ", "I", "ᵻ"],
    "ɪr": ["ɪr"],
    "iː": ["iː", "i:"],
    "ɪər": ["ɪər", "i:r", "iːr", "I@r", "i@r", "ɪəɹ", "iːɹ", "ɪə"],
    "ɪəˈr": ["ɪəˈr", "ɪə'r", "I@'r"],
    "ɪəˌr": ["ɪəˌr", "ɪə,r", "I@,r", "I@%r"],
    "oʊ": ["oʊ", "o:", "oː", "ou", "oU", "@u", "@U", "əʊ", "əu", "oʊ-"],
    "ɔː": ["ɔː", "O", "O:", "ɔ:", "ɒː", "Q:"],
    "ɔːr": ["ɔːr", "Or", "ɔɹ", "ɔ(r)", "ɔr", "ɔər", "oUr", "ɔəɹ", "ɔʊɹ", "oʊɹ", "oʊr", "oːr", "o:r", "ɔə", "ɔə(r)"],
    "ɔɪ": ["ɔɪ", "oj", "ɔj", "oi", "oɪ", "ɔi", "OI", "oy"],
    "ɔɪər": ["ɔɪər", "ɔɪr", "oyr", "ɔɪə"],
    "ʊ": ["ʊ", "U", "ᵿ"],
    "ʊr": ["ʊr", "Ur"],
    "uː": ["uː", "u:"],
    "ʊər": ["ʊər", "u:r", "uːr", "u@r", "U@r", "ʊəɹ", "ʊə"],
    "ʊəˈr": ["ʊəˈr", "ʊə'r", "U@'r"],
    "ʊəˌr": ["ʊəˌr", "ʊə,r", "U@,r", "U@%r"],
    "ʌ": ["ʌ", "V"],
    "ʌr": ["ʌr", "Vr", "ʌɹ"],
    "ɜːr": ["ɜːr", "ɝː", "ɝ", "3r", "3:r", "əːr", "@:r", "ɜɹ", "ɜ(r)", "ɜr"],
    "ə": ["ə", "@"],
    "ər": ["ər", "ɚ", "@r", "əɹ", "ə(r)"],
    "əl": ["əl", "@l", "ᵊl", "l̩"],
    "ən": ["ən", "@n", "ᵊn", "n̩"],
    "əm": ["əm", "@m", "ᵊm", "m̩"],
    "i": ["i"],
    "u": ["u"],
    "x": ["x", "kh"],
    "ʔ": ["ʔ", "?"],
    "ɒ̃": ["ɒ̃", "ɑ̃", "ɒ~", "ɑ~", "Q~"],
    "æ̃": ["æ̃", "ae~", "{~", "ã", "a~"],
    "ɜː": ["ɜː", "3", "3:", "ɜ:", "ɜ", "əː", "@:"],
    "ˈ": ["ˈ", "'", "\""],
    "ˌ": ["ˌ", ",", "%"],
    ".": [".", "·"],
    "#": ["#"],
    "|": ["!"],
    "‖": ["!!", "‖"],
    "juː": ["juː"],
    "jʊər": ["jʊər"],
}
IPAC_EN_PHONEMES = {code: label for label, codes in _IPAC_EN_LABELS.items() for code in codes}
# The separators of Module:IPAc-en/phonemes (its entries without a tooltip). ',_' separates alternative
# pronunciations ("UK x, US y" in one template); '...' marks an elided, partial transcription.
IPAC_EN_SEPARATORS = {"_": " ", "nbsp": " ", "&nbsp;": " ", ",_": ", ", "-": "-", "–": "-", "(": "(", ")": ")",
                      "...": "..."}
# Module:IPAc-en/pronunciation: label codes, matched case-insensitively, only before the first phoneme.
IPAC_EN_PRONUNCIATION_LABELS = {"lang", "pron", "local", "ipa", "also", "uk", "us", "uklang", "uslang", "ukalso",
                                "usalso", "alsouk", "alsous"}
# Phoneme-table labels that are prosodic boundaries, not sounds: an alternative holding one is dropped.
IPAC_EN_UNUSABLE = ("#", "|", "‖")


def expand_ipac_en(positional: list[str]) -> tuple[list[str], list[str]] | None:
    """Render the positional parameters of {{IPAc-en}} as Module:IPAc-en does, without the slashes.

    Returns (pronunciation labels, transcriptions): one transcription per ',_'-separated alternative; partial
    alternatives (leading or trailing '-', or '...') and ones holding a prosodic boundary are removed. Returns None
    when a parameter is not a known code, where the template renders an error. Named parameters (audio=) do not
    change the transcription.
    """
    labels: list[str] = []
    i = 0
    while i < len(positional) and positional[i].strip().lower() in IPAC_EN_PRONUNCIATION_LABELS:
        labels.append(positional[i].strip().lower())
        i += 1
    parts: list[str] = []
    for raw in positional[i:]:
        code = raw.strip()
        if code == "":
            continue
        if code in IPAC_EN_PHONEMES:
            parts.append(IPAC_EN_PHONEMES[code])
        elif code in IPAC_EN_SEPARATORS:
            parts.append(IPAC_EN_SEPARATORS[code])
        else:
            return None
    variants = []
    for variant in "".join(parts).split(", "):
        variant = " ".join(variant.split())
        if (not variant or "..." in variant or variant.startswith("-") or variant.endswith("-")
                or any(mark in variant for mark in IPAC_EN_UNUSABLE)):
            continue
        variants.append(variant)
    return labels, variants


def expand_respell(positional: list[str]) -> str:
    """Render {{respell}} as Module:Respell does: syllables joined by '-', '_' is a word space."""
    out: list[str] = []
    for raw in positional:
        v = raw.strip()
        if v in ("", "'"):
            continue
        if out and not ("_" in out[-1] or re.search(r"-\)?$", out[-1])) and not ("_" in v or re.match(r"\(?-", v)):
            out.append("-")
        out.append(v)
    return " ".join("".join(out).replace("_", " ").split())


# --------------------------------------------------------------------------------------------------------------
# Wikitext scanning: a balanced-bracket scanner is enough for the first sentence of a lead.

_COMMENT_RE = re.compile(r"<!--.*?(?:-->|$)", re.DOTALL)
_REF_RE = re.compile(r"<ref\b[^>]*/>|<ref\b[^>]*>.*?</ref\s*>", re.DOTALL | re.IGNORECASE)
_BRACKETS = (("{{", "}}"), ("{|", "|}"), ("[[", "]]"))


class Template(NamedTuple):
    name: str  # canonical: first letter lowercased, '_' -> ' ', no 'Template:' prefix
    start: int
    end: int
    positional: list[str]
    named: dict[str, str]


def clean_wikitext(text: str) -> str:
    return _REF_RE.sub("", _COMMENT_RE.sub("", text))


def bracket_end(text: str, i: int, open_: str, close: str) -> int:
    """Index just past the bracket pair opened at text[i]; -1 when unbalanced."""
    depth = 0
    j = i
    while j < len(text):
        if text.startswith(open_, j):
            depth += 1
            j += len(open_)
        elif text.startswith(close, j):
            depth -= 1
            j += len(close)
            if depth == 0:
                return j
        else:
            j += 1
    return -1


def skip_bracketed(text: str, j: int) -> int:
    """If text[j] opens a template, table or link, the index past it (end of text if unbalanced); else j."""
    for open_, close in _BRACKETS:
        if text.startswith(open_, j):
            end = bracket_end(text, j, open_, close)
            return len(text) if end < 0 else end
    return j


def canonical_template_name(name: str) -> str:
    name = " ".join(name.replace("_", " ").split())
    if name.lower().startswith("template:"):
        name = name[len("template:") :].strip()
    return name[:1].lower() + name[1:]


def parse_template(text: str, start: int, end: int) -> Template:
    """The template text[start:end] (including braces) split into name, positional and named parameters."""
    inner = text[start + 2 : end - 2]
    pieces: list[str] = []
    depth = 0
    last = j = 0
    while j < len(inner):
        two = inner[j : j + 2]
        if two in ("{{", "[["):
            depth += 1
            j += 2
        elif two in ("}}", "]]"):
            depth -= 1
            j += 2
        elif inner[j] == "|" and depth == 0:
            pieces.append(inner[last:j])
            j += 1
            last = j
        else:
            j += 1
    pieces.append(inner[last:])
    # MediaWiki numbers unnamed parameters 1, 2, ... in order; an explicit 'n=' sets the same slot, last one wins.
    numbered: dict[int, str] = {}
    named: dict[str, str] = {}
    unnamed = 0
    for piece in pieces[1:]:
        key, eq, value = piece.partition("=")
        if eq and key.strip() and not any(b in key for b in ("{{", "[[", "<")):
            key = key.strip()
            if key.isdigit() and int(key) > 0:
                numbered[int(key)] = value
            else:
                named[key] = value
        else:
            unnamed += 1
            numbered[unnamed] = piece
    positional = [numbered.get(i, "") for i in range(1, max(numbered, default=0) + 1)]
    return Template(canonical_template_name(pieces[0]), start, end, positional, named)


def apostrophe_run(text: str, j: int) -> int:
    k = j
    while k < len(text) and text[k] == "'":
        k += 1
    return k - j


def first_bold(text: str) -> tuple[str, int] | None:
    """The first bold run of the text outside templates, tables and links: (inner wikitext, index past it)."""
    j = 0
    while j < len(text):
        k = skip_bracketed(text, j)
        if k != j:
            j = k
            continue
        run = apostrophe_run(text, j)
        if run < 3:
            j += max(run, 1)
            continue
        start = k = j + run
        while k < len(text) and text[k] != "\n":
            k2 = skip_bracketed(text, k)
            if k2 != k:
                k = k2
                continue
            close = apostrophe_run(text, k)
            if close >= 3:
                return text[start:k], k + close
            k += max(close, 1)
        return None
    return None


FOOTNOTE_TEMPLATES = {"efn", "efn-ua", "efn-lr", "efn-lg", "efn-ur", "efn-la", "efn-ln", "refn", "notetag", "ntag"}
LEGACY_IPA_RE = re.compile(r"iPA-([a-z]{2,3})(?:-[A-Za-z]+)?")


def is_pronunciation_template(name: str) -> bool:
    return name in ("iPAc-en", "iPA", "respell", "lang-rus") or bool(LEGACY_IPA_RE.fullmatch(name))


def subject_segments(lead: str) -> tuple[str, list[str]] | None:
    """(bold wikitext, segments) of the lead's first bold run. Segments, in order: the body of each footnote
    directly after the bold, each pronunciation template directly after it, the parenthetical directly after those."""
    found = first_bold(lead)
    if not found:
        return None
    bold, j = found
    segments: list[str] = []
    while True:
        k = j
        while k < len(lead) and lead[k] in " \t,":
            k += 1
        if not lead.startswith("{{", k):
            break
        end = bracket_end(lead, k, "{{", "}}")
        if end < 0:
            break
        t = parse_template(lead, k, end)
        if t.name.lower() in FOOTNOTE_TEMPLATES:
            segments.append(t.positional[0] if t.positional else "")
        elif is_pronunciation_template(t.name):
            segments.append(lead[k:end])
        else:
            break
        j = end
    while j < len(lead) and lead[j] in " \t":
        j += 1
    if j < len(lead) and lead[j] == "(":
        depth = 0
        m = j
        while m < len(lead) and not lead.startswith("\n\n", m):
            m2 = skip_bracketed(lead, m)
            if m2 != m:
                m = m2
                continue
            depth += {"(": 1, ")": -1}.get(lead[m], 0)
            if depth == 0:
                break
            m += 1
        segments.append(lead[j + 1 : m])
    return bold, segments


def segment_templates(segment: str) -> list[Template]:
    """Top-level templates of a segment in order, up to its first bold run (which names something else)."""
    items: list[Template] = []
    j = 0
    while j < len(segment):
        if apostrophe_run(segment, j) >= 3:
            break
        if segment.startswith("{{", j):
            end = bracket_end(segment, j, "{{", "}}")
            if end < 0:
                break
            items.append(parse_template(segment, j, end))
            j = end
            continue
        k = skip_bracketed(segment, j)
        j = k if k != j else j + max(apostrophe_run(segment, j), 1)
    return items


# --------------------------------------------------------------------------------------------------------------
# Names

_LINK_RE = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
_EXT_LINK_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+\s*([^\]]*)\]")
_TAG_RE = re.compile(r"<[^<>]+>")
_ITALIC_RE = re.compile(r"''([^']+)''")


def lang_template_text(t: Template) -> tuple[str, str] | None:
    """(ISO 639-1 language, text) of a {{lang}}, {{langx}}, {{native name}} or legacy {{lang-xx}} template."""
    if t.name in ("lang", "langx", "native name") and len(t.positional) >= 2:
        return to_iso639_1(t.positional[0]), t.positional[1]
    m = re.fullmatch(r"lang-([a-zA-Z]{2,3})(?:-.*)?", t.name)
    if m and t.positional:
        return to_iso639_1(m.group(1)), t.positional[0]
    return None


def strip_markup(text: str) -> str:
    """Plain text of a short wikitext span: links flattened, text-bearing templates replaced by their text, other
    templates removed."""
    out: list[str] = []
    j = 0
    while j < len(text):
        if text.startswith("{{", j):
            end = bracket_end(text, j, "{{", "}}")
            if end < 0:
                break
            t = parse_template(text, j, end)
            lang = lang_template_text(t)
            if lang:
                out.append(strip_markup(lang[1]))
            elif t.name in ("nowrap", "nobold", "noitalic", "linktext") and t.positional:
                out.append(strip_markup(t.positional[0]))
            elif t.name in ("nbsp", "sp", "space"):
                out.append(" ")
            j = end
            continue
        out.append(text[j])
        j += 1
    s = "".join(out)
    for _ in range(3):
        s = _LINK_RE.sub(lambda m: m.group(1), s)
    s = _EXT_LINK_RE.sub(lambda m: m.group(1), s)
    s = html.unescape(_TAG_RE.sub("", s)).replace("'''", "").replace("''", "")
    return " ".join(s.split())


def clean_name(text: str) -> str | None:
    """NFC surface form of a name span, or None when it is not one clean name."""
    s = strip_markup(text)
    s = re.sub(r"\s*\([^()]*\)", "", s)  # parenthesised parts inside the bold
    s = re.sub(r"[\"“”„«»][^\"“”„«»]+[\"“”„«»]", " ", s)  # quoted nicknames
    s = unicodedata.normalize("NFC", " ".join(s.split()).strip(" ,;:."))
    if not s or len(s) > 80 or re.search(r"[0-9{}\[\]|<>=/;,:!?@#$%^&*+_\"“”]", s):
        return None
    return s


# --------------------------------------------------------------------------------------------------------------
# Which part of the name a transcription covers

_VOWEL_IPA = frozenset("aeiouyɑɒæɐəɛɜɞɪɨɔøœɶʊʉʌɯɤɘɵʏɚɝ")
_VOWEL_LIKE = ("j", "w", "ʔ", "ʕ", "h", "ɥ", "ʋ", "ɰ")
# Folded first letter -> IPA prefixes its sound may start with, across the languages of the data (English
# readings, Romance, Germanic, Slavic, Celtic, Turkish, Hungarian, Vietnamese, pinyin, romanised Arabic/Japanese).
INITIAL_SOUNDS = {
    "b": ("b", "p", "β", "ɓ", "v", "w", "m"),
    "c": ("k", "s", "tʃ", "ts", "θ", "ʃ", "ç", "tɕ", "dʒ", "c", "ɕ", "x", "ʂ", "tʂ", "ʈʂ", "q", "χ", "ʦ", "ʧ", "h",
          "ɡ", "z", "ʒ"),
    "d": ("d", "ð", "dʒ", "ɖ", "dz", "t", "ɗ", "z", "j", "ɣ", "dʐ", "ɖʐ", "dʑ", "ʤ", "ʣ", "ɟ"),
    "f": ("f", "ɸ", "v", "p"),
    "g": ("ɡ", "dʒ", "ʒ", "x", "ɣ", "h", "ɟ", "ʁ", "j", "z", "k", "n", "ɲ", "ʎ", "ŋ", "χ", "ʤ", "ɢ", "w"),
    "h": ("h", "ɦ", "x", "ç", "ħ", "ʍ", "χ") + _VOWEL_LIKE,  # silent h: vowels are added below
    "j": ("dʒ", "j", "ʒ", "h", "x", "ʝ", "ɟ", "tɕ", "dʑ", "ʈʂ", "d", "χ", "w", "ʤ", "ɨ"),
    "k": ("k", "c", "x", "q", "ɡ", "n", "ɕ", "ç", "χ", "tɕ", "tʃ"),
    "l": ("l", "ɫ", "ʎ", "ɬ", "ʝ", "j", "w", "θ", "ʟ"),
    "m": ("m", "ɱ", "v", "w", "n", "b", "ɓ"),
    "n": ("n", "ɲ", "ŋ", "ɳ"),
    "p": ("p", "f", "b", "s", "t", "n", "ɸ"),
    "q": ("k", "q", "tɕ", "tʃ", "ɢ", "χ", "ʔ", "w", "ʕ", "c", "ɕ", "x", "ʃ", "ʂ"),
    "r": ("r", "ɹ", "ʁ", "ʀ", "ɾ", "ɻ", "ʐ", "ʒ", "ɽ", "h", "x", "χ", "ɣ", "ʂ"),
    "s": ("s", "ʃ", "z", "ʂ", "ɕ", "θ", "ʒ", "ɧ", "h", "x", "ts", "ʑ", "ʐ"),
    "t": ("t", "θ", "ð", "tʃ", "ʈ", "ts", "ʦ", "ʧ", "tɕ", "ʈʂ", "d", "c", "h", "ɕ", "ç", "ʃ", "tʂ", "ɗ"),
    "v": ("v", "f", "w", "β", "ʋ", "b"),
    "w": ("w", "v", "ʋ", "ʍ", "hw", "β", "r", "ɰ", "h"),  # Welsh w is a vowel: vowels are added below
    "x": ("z", "ks", "ɡz", "ʃ", "x", "ɕ", "s", "h", "k", "ǁ", "ʂ", "χ", "ɡ", "ç", "ʒ", "dʒ"),
    "z": ("z", "ts", "θ", "ʒ", "s", "dz", "ʐ", "ð", "ʦ", "ʣ", "tʃ", "ʑ", "ʈʂ", "dʒ", "tʂ", "ʂ", "ʃ", "dʐ", "dʑ"),
    "ł": ("w", "l", "ɫ"),
}
for _letter in "aeiouy":
    INITIAL_SOUNDS[_letter] = _VOWEL_LIKE
VOWEL_INITIAL_LETTERS = "aeiouyhw"  # letters whose sound may start with a vowel
_LETTER_FOLD = {"đ": "d", "ð": "d", "þ": "t", "ø": "o", "æ": "a", "œ": "o", "ß": "s", "ı": "i", "ħ": "h"}
_IPA_LEADING_MARKS = "ˈˌ.()‿ʼ'ˀ-ˑː ͜͡"


def initial_letter(token: str) -> str | None:
    """Folded first letter of a token ('ł' kept), skipping apostrophes; None for a non-Latin-script token."""
    for ch in token.lower():
        if ch == "ł":
            return ch
        ch = unicodedata.normalize("NFKD", _LETTER_FOLD.get(ch, ch))[0]
        if "a" <= ch <= "z":
            return ch
        if unicodedata.category(ch).startswith("L"):
            return None
    return None


def initial_compatible(token: str, ipa_word: str) -> bool:
    """Whether a written word may begin with the sound that begins an IPA word (always true for non-Latin script)."""
    letter = initial_letter(token)
    if letter is None:
        return True
    w = unicodedata.normalize("NFC", ipa_word.replace("\u0361", "").replace("\u035c", "").replace("g", "ɡ"))
    w = w.lstrip(_IPA_LEADING_MARKS)
    if not w:
        return False
    if letter in VOWEL_INITIAL_LETTERS and unicodedata.normalize("NFD", w)[0] in _VOWEL_IPA:
        return True
    return any(w.startswith(sound) for sound in INITIAL_SOUNDS.get(letter, ()))


# IPA symbol -> rough Latin spelling, for scoring how well a written word matches a transcribed one.
_IPA_TO_LATIN = {
    "ʃ": "sh", "ʒ": "zh", "θ": "th", "ð": "th", "ŋ": "ng", "ɲ": "ny", "ʎ": "ly", "ɡ": "g", "x": "kh", "χ": "kh",
    "ɣ": "g", "ʁ": "r", "ɹ": "r", "ɾ": "r", "ʀ": "r", "ɻ": "r", "ɽ": "r", "ʐ": "zh", "ʂ": "sh", "ɕ": "sh",
    "ʑ": "zh", "ç": "h", "ħ": "h", "ɦ": "h", "ʔ": "", "ʕ": "", "j": "y", "ʋ": "v", "β": "b", "ɸ": "f",
    "ɟ": "gy", "ɫ": "l", "ɬ": "ll", "ɓ": "b", "ɗ": "d", "ʈ": "t", "ɖ": "d", "ɳ": "n", "ɱ": "m", "ɥ": "w",
    "ɰ": "w", "ʝ": "y", "ɢ": "g", "ʧ": "ch", "ʤ": "j", "ʦ": "ts", "ʣ": "dz",
    "ɑ": "a", "ɐ": "a", "æ": "a", "ə": "e", "ɛ": "e", "ɜ": "e", "ɞ": "e", "ɘ": "e", "ɚ": "er", "ɝ": "er",
    "ɪ": "i", "ɨ": "i", "ɔ": "o", "ɒ": "o", "ɵ": "o", "ɤ": "o", "ø": "o", "œ": "o", "ɶ": "o", "ʊ": "u",
    "ʉ": "u", "ʌ": "u", "ɯ": "u", "ʏ": "u", "y": "u",
}
_DIGRAPHS = (("tʃ", "ch"), ("dʒ", "j"), ("ts", "ts"), ("tɕ", "ch"), ("dʑ", "j"))


def ipa_to_latin(ipa: str) -> str:
    s = unicodedata.normalize("NFD", ipa.replace("\u0361", "").replace("\u035c", "").replace("g", "ɡ"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    for pair, latin in _DIGRAPHS:
        s = s.replace(pair, latin)
    return "".join(_IPA_TO_LATIN.get(c, c if "a" <= c <= "z" else "") for c in s)


def fold_word(word: str) -> str:
    s = "".join(_LETTER_FOLD.get(c, c) for c in word.lower())
    return "".join(c for c in unicodedata.normalize("NFKD", s) if "a" <= c <= "z")


_SKELETON_CLASSES = str.maketrans({"c": "k", "q": "k", "z": "s", "w": "v"})


def consonant_skeleton(latin: str) -> str:
    return re.sub(r"[aeiouyh]", "", latin).translate(_SKELETON_CLASSES)


def spelling_similarity(word: str, ipa_word: str) -> float:
    """0-1 similarity of a Latin-script word and the rough Latin spelling of an IPA word: the mean of the
    difflib ratios of the full strings and of their consonant skeletons."""
    a, b = fold_word(word), ipa_to_latin(ipa_word)
    full = difflib.SequenceMatcher(None, a, b).ratio()
    skeleton = difflib.SequenceMatcher(None, consonant_skeleton(a), consonant_skeleton(b)).ratio()
    return (full + skeleton) / 2


ALIGN_MIN_SIMILARITY = 0.3
ALIGN_MIN_MARGIN = 0.1


def align_name(name: str, ipa: str) -> str | None:
    """The part of `name` that `ipa` transcribes, or None when it is unclear.

    A name in a script written without spaces is taken whole. Otherwise a candidate is a run of consecutive words
    (split at spaces; failing that, also at hyphens and dashes) as many as the transcription's words (split at
    spaces and liaison ties), each starting with a letter that fits its sound. When the words match one to one the
    whole name is kept. When the transcription covers fewer words, Latin-script candidates are scored by spelling
    similarity and the best is kept when it scores at least ALIGN_MIN_SIMILARITY and beats the runner-up by
    ALIGN_MIN_MARGIN; other scripts need exactly one candidate.
    """
    if " " not in name and initial_letter(name) is None:
        return name
    ipa_words = ipa.replace("‿", " ").split()
    k = len(ipa_words)
    for pattern in (r"\S+", r"[^\s\-‐–—]+"):
        spans = [(m.start(), m.end()) for m in re.finditer(pattern, name)]
        if len(spans) < k:
            continue
        if len(spans) == k:
            words = [name[a:b] for a, b in spans]
            if all(initial_compatible(w, iw) for w, iw in zip(words, ipa_words)):
                return name
            continue
        scored: list[tuple[float, str]] = []
        for s in range(len(spans) - k + 1):
            run = spans[s : s + k]
            words = [name[a:b] for a, b in run]
            if not all(initial_compatible(w, iw) for w, iw in zip(words, ipa_words)):
                continue
            latin = all(initial_letter(w) is not None for w in words)
            score = sum(spelling_similarity(w, iw) for w, iw in zip(words, ipa_words)) / k if latin else 1.0
            scored.append((score, name[run[0][0] : run[-1][1]]))
        if not scored:
            continue
        scored.sort(reverse=True)
        best, text = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if best >= ALIGN_MIN_SIMILARITY and best - runner_up >= ALIGN_MIN_MARGIN:
            return text
        return None
    return None


# --------------------------------------------------------------------------------------------------------------
# Pronunciations of the subject

_IPA_BAD_RE = re.compile(r"[{}\[\]<>=|0-9A-Z]|''")
_LABEL_RE = re.compile(r"^[^:]*:")


def clean_native_ipa(text: str) -> str | None:
    """Transcription of an {{IPA}} template: brackets stripped, first of several alternatives kept, ASCII stand-ins
    for stress (') and length (:) replaced by ˈ and ː."""
    s = html.unescape(text).strip().strip("/[] ")
    s = re.split(r"\s*(?:,|;|~|\bor\b)\s*", s)[0]
    s = unicodedata.normalize("NFC", " ".join(s.split()).strip("/[] "))
    if not s or _IPA_BAD_RE.search(s):
        return None
    return s.replace("'", "ˈ").replace(":", "ː")


def only_punctuation(text: str) -> bool:
    """True when a gap between templates holds nothing but punctuation and an optional 'Label:' prefix."""
    s = _LABEL_RE.sub("", strip_markup(text).strip())
    return not re.sub(r"[\s,;:()\-–—]", "", s)


def native_reading(t: Template) -> tuple[str, str, str | None] | None:
    """(ISO 639-1 language, raw transcription, own name text) of a native-reading template, else None."""
    if t.name == "iPA" and len(t.positional) >= 2 and t.positional[0].strip():
        return to_iso639_1(t.positional[0]), t.positional[1], None
    legacy = LEGACY_IPA_RE.fullmatch(t.name)
    if legacy and t.positional:
        return to_iso639_1(legacy.group(1)), t.positional[0], None
    if t.name == "lang-rus" and t.named.get("p", "").strip() and t.positional:
        return "ru", t.named["p"], t.positional[0]
    return None


def extract_subject(lead: str) -> dict:
    """Pronunciations of the subject's name in a lead.

    Returns {"bold": wikitext of the name, "english": {labels, variants, respell} or None, "native": {lang, name,
    ipa} or None, "native_drop": reason or None}; or {"reason": ...} when the lead has no bold name. The first
    {{IPAc-en}} that expands is the English reading. The first native-reading template is the native one; its name
    is the italic text or language template directly before it (only punctuation or a 'Label:' between), else the
    bold name when nothing but a label or a 'pronounced' phrase precedes it in its clause, else it is dropped.
    """
    found = subject_segments(clean_wikitext(lead))
    if not found:
        return {"reason": "no_bold"}
    bold, segments = found
    english: dict | None = None
    native: dict | None = None
    native_drop: str | None = None
    for segment in segments:
        items = segment_templates(segment)
        prev_end = 0
        pending: tuple[str, str] | None = None  # (language or "", name text) not yet given a reading
        for idx, t in enumerate(items):
            between = segment[prev_end : t.start]
            italics = _ITALIC_RE.findall(between)
            if italics:
                pending = ("", italics[-1])
                between = between[between.rfind("''") + 2 :]
            reading = native_reading(t)
            if t.name == "iPAc-en" and english is None:
                expanded = expand_ipac_en(t.positional)
                if expanded and expanded[1]:
                    respell: list[str] = []
                    gap_from = t.end
                    for nxt in items[idx + 1 :]:
                        if nxt.name != "respell" or segment[gap_from : nxt.start].strip(" ,"):
                            break
                        respell.append(expand_respell(nxt.positional))
                        gap_from = nxt.end
                    english = {"labels": expanded[0], "variants": expanded[1], "respell": " ".join(respell) or None}
            elif reading and native is None and native_drop is None:
                lang, ipa_raw, own_name = reading
                ipa = clean_native_ipa(ipa_raw)
                if lang == "en" or ipa is None:
                    prev_end = t.end
                    continue
                if own_name is not None:
                    native = {"lang": lang, "name": own_name, "ipa": ipa}
                elif pending is not None:
                    if not only_punctuation(between):
                        native_drop = "native_name_unclear"
                    elif pending[0] and pending[0] != lang:
                        native_drop = "native_lang_mismatch"
                    else:
                        native = {"lang": lang, "name": pending[1], "ipa": ipa}
                elif only_punctuation(between) or re.search(r"pronoun", strip_markup(between), re.I):
                    native = {"lang": lang, "name": bold, "ipa": ipa}
                else:
                    native_drop = "native_name_unclear"
                pending = None
            else:
                lang_text = lang_template_text(t)
                if lang_text:
                    pending = lang_text
            prev_end = t.end
    return {"bold": bold, "english": english, "native": native, "native_drop": native_drop}


def rows_for_article(title: str, qid: str | None, kind: str, lead: str, stats: dict[str, int]) -> list[dict]:
    """Dataset rows of one article: one per pronounced surface form (both readings in one row when they cover
    the same form)."""

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    found = extract_subject(lead)
    if "reason" in found:
        count(found["reason"])
        return []
    readings: dict[str, dict] = {}
    bold_name = clean_name(found["bold"])
    english = found["english"]
    if english:
        count("english_template")
        name = align_name(bold_name, english["variants"][0]) if bold_name else None
        if name:
            readings.setdefault(name, {})["english"] = english
        else:
            count("english_drop_name" if bold_name is None else "english_drop_alignment")
    native = found["native"]
    if found["native_drop"]:
        count(found["native_drop"])
    if native:
        count("native_template")
        surface = clean_name(native["name"])
        name = align_name(surface, native["ipa"]) if surface else None
        if name:
            readings.setdefault(name, {})["native"] = native
        else:
            count("native_drop_name" if surface is None else "native_drop_alignment")
    rows = []
    for name, r in readings.items():
        e, n = r.get("english"), r.get("native")
        rows.append({
            "name": name, "wiki_title": title, "qid": qid, "kind": kind,
            "english_ipa": e["variants"][0] if e else None,
            "english_respell": e["respell"] if e else None,
            "native_lang": n["lang"] if n else None,
            "native_ipa": n["ipa"] if n else None,
            "source": "wikipedia",
        })
    return rows


def iter_cached_leads(cache: Path):
    for path in sorted((cache / "leads").glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield from json.load(f).items()


def extract_all(cache: Path, out: Path) -> None:
    stats: dict[str, int] = {}
    candidates: list[tuple[str, str, str]] = []
    for title, entry in iter_cached_leads(cache):
        stats["articles"] = stats.get("articles", 0) + 1
        if entry.get("lead") and entry.get("qid"):
            candidates.append((title, entry["qid"], entry["lead"]))
    # Classify only articles that yield a reading for their subject: far fewer SPARQL queries.
    probe: dict[str, int] = {}
    with_reading = [c for c in candidates if rows_for_article(c[0], c[1], "", c[2], probe)]
    classes = classify(cache, [qid for _, qid, _ in with_reading])
    rows: list[dict] = []
    for title, qid, lead in with_reading:
        human, place = classes.get(qid, (False, False))
        kind = "person" if human else "place" if place else None
        if kind is None:
            stats["not_person_or_place"] = stats.get("not_person_or_place", 0) + 1
            continue
        stats[f"articles_{kind}"] = stats.get(f"articles_{kind}", 0) + 1
        rows.extend(rows_for_article(title, qid, kind, lead, stats))
    stats["rows"] = len(rows)
    stats["articles_with_reading"] = len(with_reading)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True))
    print(json.dumps(stats, indent=2, sort_keys=True))


# --------------------------------------------------------------------------------------------------------------
# CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["titles", "fetch", "extract", "all"])
    ap.add_argument("--cache", type=Path, default=Path("/home/ben/halo-logs/pron/wiki_cache"))
    ap.add_argument("--out", type=Path, default=Path("/home/ben/halo-logs/pron/dataset/wikipedia.jsonl"))
    ap.add_argument("--max-minutes", type=float, default=120.0, help="stop starting new fetch batches after this")
    ap.add_argument("--workers", type=int, default=3, help="concurrent requests (all share the 4 req/s limit)")
    args = ap.parse_args()

    titles = list_titles(args.cache)
    print(f"{len(titles)} titles, {(len(titles) + BATCH - 1) // BATCH} batches", flush=True)
    if args.stage in ("fetch", "all"):
        fetch_all(args.cache, titles, args.max_minutes, args.workers)
    if args.stage in ("extract", "all"):
        extract_all(args.cache, args.out)


if __name__ == "__main__":
    main()
