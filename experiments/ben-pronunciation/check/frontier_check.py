"""Frontier references for the Day-1 check through OpenRouter (same prompts and parser as the open models).

  varlock run --path ../../ben-cpt-poker -- python3 frontier_check.py --check-set check_set.jsonl \
      --model google/gemini-4-carbon --out pred_gemini-4-carbon.jsonl

Options for a fair comparison with fine-tuned models:
  --shots 9 --train train.tsv   K in-context examples (one per language first, then round-robin), drawn with a
                                fixed seed from say-my-name's train split, never a check-set spelling
  --variants untagged           score only the tag-free prompt
  --reasoning-effort low        cap reasoning on reasoning models (OpenRouter `reasoning.effort`)
  --provider nebius             pin one provider with no fallback (e.g. Nebius Token Factory through BYOK)
  --require-byok                send one call alone first, and stop at the first call OpenRouter did not bill to
                                a BYOK key, so a run never drains OpenRouter's prepaid credit by accident: no
                                new call starts after it, and only the calls already in flight finish
The total OpenRouter cost and whether each call ran on a BYOK key are printed at the end, on a stop too.
A network error, a 429 or a 5xx is retried with backoff; another 4xx, or a reply that does not parse after
OpenRouter billed it, is not.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import random
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from answers import parse_answer


def fold(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.casefold())
    return "".join(ch for ch in s if not unicodedata.combining(ch)).strip()


def _load_train_pool(path: Path, exclude: set[str]) -> list[tuple[str, str, str]]:
    """Load (name, lang, ipa) rows from say-my-name train.tsv or SFT train.jsonl, excluding exact folded spellings."""
    rows: list[tuple[str, str, str]] = []
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ans = json.loads(d["messages"][-1]["content"])
                if fold(d["name"]) not in exclude:
                    rows.append((d["name"], ans["language"], ans["ipa"]))
    else:
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if fold(row["name"]) not in exclude:
                    rows.append((row["name"], row["lang"], row["ipa"]))
    return rows


def few_shot_examples(train_path: Path, k: int, exclude: set[str], seed: int) -> list[tuple[str, str, str]]:
    """k (name, lang, ipa) rows: one per language, then round-robin, skipping any excluded folded spelling."""
    by_lang: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for name, lang, ipa in _load_train_pool(train_path, exclude):
        by_lang[lang].append((name, lang, ipa))
    rng = random.Random(seed)
    pools = {lang: rng.sample(rows, min(len(rows), k)) for lang, rows in sorted(by_lang.items())}
    out: list[tuple[str, str, str]] = []
    while len(out) < k:
        for lang in sorted(pools):
            if pools[lang] and len(out) < k:
                out.append(pools[lang].pop())
    rng.shuffle(out)
    return out


def _char_ngrams(name: str) -> Counter[str]:
    s = f"^{name.lower()}$"
    return Counter(s[i : i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1))


class NgramRetriever:
    """Character 2-4-gram cosine nearest-neighbour shot selector (deduplicated per (folded name, language))."""

    def __init__(self, train_path: Path, exclude: set[str]) -> None:
        seen: set[tuple[str, str]] = set()
        self.items: list[tuple[str, str, str, Counter[str], float]] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        for name, lang, ipa in _load_train_pool(train_path, exclude):
            key = (fold(name), lang)
            if key in seen:
                continue
            seen.add(key)
            grams = _char_ngrams(name)
            norm = math.sqrt(sum(v * v for v in grams.values())) or 1.0
            idx = len(self.items)
            self.items.append((name, lang, ipa, grams, norm))
            for g in grams:
                self.postings[g].append(idx)

    def query(self, name: str, k: int) -> list[tuple[str, str, str]]:
        qg = _char_ngrams(name)
        qn = math.sqrt(sum(v * v for v in qg.values())) or 1.0
        dots: dict[int, int] = defaultdict(int)
        for g, v in qg.items():
            for idx in self.postings.get(g, ()):
                dots[idx] += v * self.items[idx][3][g]
        scored = [(dot / (qn * self.items[idx][4]), self.items[idx][0], idx) for idx, dot in dots.items()]
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = [self.items[idx][:3] for _, _, idx in scored[:k]]
        # Place the closest neighbour last (recency bias in few-shot turns).
        return list(reversed(top))


def with_shots(messages: list[dict[str, str]], shots: list[tuple[str, str, str]]) -> list[dict[str, str]]:
    """Insert the examples as prior user/assistant turns between the system prompt and the question."""
    system, rest = messages[:1], messages[1:]
    turns: list[dict[str, str]] = []
    for name, lang, ipa in shots:
        turns.append({"role": "user", "content": f"Name: {name}"})
        turns.append({"role": "assistant", "content": json.dumps({"language": lang, "ipa": ipa}, ensure_ascii=False)})
    return system + turns + rest


class NotByokError(RuntimeError):
    """A call was not billed to a BYOK key under --require-byok; cost is what OpenRouter billed for it."""

    def __init__(self, message: str, cost: float) -> None:
        super().__init__(message)
        self.cost = cost


class StoppedError(RuntimeError):
    """A call that was not sent because the run had already stopped."""


def chat(args: argparse.Namespace, messages: list[dict[str, str]], key: str, stop: threading.Event) -> dict:
    """One OpenRouter call. Sets stop and raises NotByokError when --require-byok and the call was not BYOK."""
    body: dict = {"model": args.model, "messages": messages, "temperature": 0.0, "max_tokens": args.max_tokens,
                  "usage": {"include": True}}
    if args.reasoning_effort:
        body["reasoning"] = {"effort": args.reasoning_effort}
    if args.provider:
        body["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(5):
        if stop.is_set():
            raise StoppedError("not sent: the run stopped")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    # A 200 was billed: a reply that does not parse raises rather than paying again.
    d = json.loads(raw)
    u = d.get("usage") or {}
    cost = float(u.get("cost") or 0.0)
    if args.require_byok and not u.get("is_byok"):
        stop.set()
        raise NotByokError(
            f"{args.model} via {d.get('provider')} was not billed to a BYOK key (cost ${cost:.4f}); add "
            "the model to that provider's key in OpenRouter's BYOK settings or drop --require-byok",
            cost,
        )
    return {
        "text": d["choices"][0]["message"].get("content") or "",
        "cost": cost,
        "byok": bool(u.get("is_byok")),
        "provider": d.get("provider"),
    }


def run_jobs(run_job, jobs: list, workers: int, probe_first: bool, stop: threading.Event) -> list[dict]:
    """Results of run_job over jobs, in order. probe_first runs the first job alone before the pool starts. On the
    first failed call (a NotByokError, or an error left after retries) no new job starts: stop is set, queued jobs
    are cancelled, the jobs in flight finish, and the run exits with the cost billed so far."""
    results: list[dict | None] = [None] * len(jobs)
    errors: list[Exception] = []
    billed = 0.0
    start = 0
    if probe_first and jobs:
        try:
            results[0] = run_job(jobs[0])
        except NotByokError as e:
            raise SystemExit(f"{e}\nstopped after the first call; OpenRouter cost ${e.cost:.4f}") from e
        start = 1
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(run_job, jobs[i]): i for i in range(start, len(jobs))}
        for fut in concurrent.futures.as_completed(futures):
            if fut.cancelled():
                continue
            try:
                results[futures[fut]] = fut.result()
            except StoppedError:
                pass
            except Exception as e:
                billed += e.cost if isinstance(e, NotByokError) else 0.0
                if not errors:
                    stop.set()
                    for other in futures:
                        other.cancel()
                errors.append(e)
    if errors:
        billed += sum(r["cost"] for r in results if r is not None)
        raise SystemExit(
            f"{errors[0]}\nstopped: {len(errors)} calls failed, {sum(r is not None for r in results)} "
            f"of {len(jobs)} finished; OpenRouter cost ${billed:.4f}"
        ) from errors[0]
    return results  # type: ignore[return-value]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-set", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--variants", default="untagged,tagged")
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--train", type=Path, default=None, help="say-my-name train.tsv or sft train.jsonl for --shots")
    p.add_argument("--shot-seed", type=int, default=0)
    p.add_argument("--retrieve", action="store_true", help="pick per-query nearest-neighbour shots by char 2-4-grams")
    p.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default=None)
    p.add_argument("--provider", default=None)
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--require-byok", action="store_true")
    args = p.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set: run through `varlock run`")

    rows = [json.loads(l) for l in args.check_set.open(encoding="utf-8")]
    exclude = {fold(r["name"]) for r in rows}
    shots: list[tuple[str, str, str]] = []
    retriever: NgramRetriever | None = None
    if args.shots:
        if not args.train:
            raise SystemExit("--shots needs --train")
        if args.retrieve:
            retriever = NgramRetriever(args.train, exclude)
            print(f"retriever indexed {len(retriever.items)} unique (name, lang) pairs from {args.train}")
        else:
            shots = few_shot_examples(args.train, args.shots, exclude, args.shot_seed)
            print("shots:", [(n, l) for n, l, _ in shots])
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    jobs = [(r, v) for r in rows for v in variants]

    stop = threading.Event()

    def run_job(job: tuple[dict, str]) -> dict:
        r, v = job
        s = retriever.query(r["name"], args.shots) if retriever is not None else shots
        return chat(args, with_shots(r["prompts"][v], s), key, stop)

    res = run_jobs(run_job, jobs, args.workers, probe_first=args.require_byok, stop=stop)
    with args.out.open("w", encoding="utf-8") as f:
        for (r, v), out in zip(jobs, res):
            f.write(json.dumps({"id": r["id"], "variant": v, "raw": out["text"], "shots": args.shots,
                                **parse_answer(out["text"])}, ensure_ascii=False) + "\n")
    providers = sorted({str(o["provider"]) for o in res})
    print(f"wrote {len(jobs)} predictions to {args.out} | OpenRouter cost ${sum(o['cost'] for o in res):.3f} | "
          f"BYOK calls {sum(o['byok'] for o in res)}/{len(res)} | providers {providers}")


if __name__ == "__main__":
    main()
