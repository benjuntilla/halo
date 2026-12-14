"""Speech round trip: speak each check-set name with ElevenLabs Eleven v4, recognize the audio as phones, score
the phones against the gold reading.

Arms (one audio clip per distinct input text; a text shared by two arms is synthesized once):
  plain   the spelling, as apps send it today
  gold    the gold IPA inline between slashes (ceiling: what the voice and the recognizer lose on correct IPA)
  ours    v1.1 (a)'s untagged predicted IPA inline
  fable   Claude Fable 5.2 retrieved 9-shot IPA inline

  python3 tts_roundtrip.py synth [--pilot 20]                # host python: ElevenLabs through the Composio MCP
  /tmp/lxv/bin/python tts_roundtrip.py recognize [--pilot 20] # wav2vec2 phone recognizer, CPU
  python3 tts_roundtrip.py score [--pilot 20] [--out summary.json] [--show 20]

Every step is resumable: audio (mp3 plus a 16 kHz mono wav made by ffmpeg) and recognitions are cached under
--cache, keyed by model, voice, settings and text. Synthesis reaches ElevenLabs through the Composio MCP server with
the OAuth token pi stores in --mcp-auth (default ~/.pi/agent/mcp-auth.json, the author's own ElevenLabs connection);
the token is read at each request and never written anywhere. Nothing secret is in this repository, and a reader
without that connection cannot run `synth`; `recognize` and `score` work from a cache of clips.

Each clip's record goes to synth.jsonl as soon as its wav is written, so a failure loses no clip that was already
paid for. A quota or credit error, a failed MCP request (a 401 included), a download or an ffmpeg error stops the
run: batches not yet sent are cancelled, batches already sent finish and are recorded, and the run exits non-zero
with what was synthesized; a rerun synthesizes only the clips still missing. A clip ElevenLabs refuses for another
reason is recorded as failed, and the run goes on.

Scoring uses ipa_metrics.score (notation-agnostic PER, the normalization of every table in the README) against the
reading score.py uses (an id listed twice is scored against its last-listed reading). The recognizer's Mandarin
tone digits are stripped, as say-my-name's recognizers.py does. Fidelity is the PER of the recognized phones
against the arm's own input IPA, so "the voice ignored the IPA" and "the IPA was wrong" can be told apart.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics as st
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from ipa_metrics import score

LOGS = Path("/home/ben/halo-logs/pron")
MCP_URL = "https://connect.composio.dev/mcp"
MCP_AUTH_KEY = "mcp__composio|" + MCP_URL
MODEL_ID = "eleven_v4"
VOICE_ID = "21m00Tcm4TlvDq8ikWAM"
# ELEVENLABS_GET_VOICE on Dec 9: professional voice, neutral American accent, verified on eleven_v4 for English only.
VOICE_NAME = "Janet"
# ElevenLabs' documented defaults, written out so the run records them.
VOICE_SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True}
SEED = 0
OUTPUT_FORMAT = "mp3_44100_128"
RECOGNIZER = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ARMS = ("plain", "gold", "ours", "fable")
IPA_ARMS = ("gold", "ours", "fable")
COMPARISONS = (("ours", "plain"), ("fable", "plain"), ("ours", "fable"), ("gold", "plain"))
QUOTA_WORDS = ("quota", "credit", "insufficient", "exceeds your", "limit reached", "payment")


class QuotaError(RuntimeError):
    pass


# ---------------------------------------------------------------- items


def load_items(args: argparse.Namespace) -> list[dict]:
    """One item per check-set row: its gold (score.py's reading for the id) and the text of each arm."""
    rows = [json.loads(line) for line in args.check_set.open(encoding="utf-8")]
    gold_by_id = {r["id"]: r["ipa"] for r in rows}
    ours = [r for r in map(json.loads, args.ours.open(encoding="utf-8")) if r["variant"] == "untagged"]
    fable = [json.loads(line) for line in args.fable.open(encoding="utf-8")]
    if len(ours) != len(rows) or len(fable) != len(rows):
        raise SystemExit(f"prediction files must have one row per check row: {len(rows)}, {len(ours)}, {len(fable)}")
    items = []
    for i, (r, o, f) in enumerate(zip(rows, ours, fable)):
        if not (r["id"] == o["id"] == f["id"]):
            raise SystemExit(f"row {i}: ids differ across files: {r['id']}, {o['id']}, {f['id']}")
        if not (o.get("ipa") and f.get("ipa")):
            raise SystemExit(f"row {i} ({r['id']}): a prediction has no IPA")
        inputs = {"gold": gold_by_id[r["id"]], "ours": o["ipa"], "fable": f["ipa"]}
        inputs = {k: v.strip().strip("/[]").strip() for k, v in inputs.items()}
        texts = {"plain": r["name"], **{k: f"/{v}/" for k, v in inputs.items()}}
        items.append(
            {
                "row": i,
                "id": r["id"],
                "name": r["name"],
                "lang": r["lang"],
                "gold": gold_by_id[r["id"]],
                "inputs": inputs,
                "texts": texts,
            }
        )
    if args.pilot:
        items = pilot_items(items, args.pilot)
    return items


def pilot_items(items: list[dict], n: int) -> list[dict]:
    """The first n distinct names taken round-robin over the languages, in check-set order."""
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    picked, seen = [], set()
    queues = [list(by_lang[k]) for k in sorted(by_lang)]
    while len(picked) < n and any(queues):
        for q in queues:
            while q and q[0]["id"] in seen:
                q.pop(0)
            if q and len(picked) < n:
                it = q.pop(0)
                picked.append(it)
                seen.add(it["id"])
    return picked


def clip_key(text: str) -> str:
    spec = json.dumps([MODEL_ID, VOICE_ID, VOICE_SETTINGS, SEED, OUTPUT_FORMAT, text], ensure_ascii=False)
    return hashlib.sha256(spec.encode()).hexdigest()[:20]


def read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.open(encoding="utf-8"))}


_append_lock = threading.Lock()


def append_jsonl(path: Path, rec: dict) -> None:
    with _append_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- synthesis: Composio MCP, then ElevenLabs


def mcp_call(auth_path: Path, tool: str, arguments: dict, req_id: int) -> dict:
    token = json.loads(auth_path.read_text())[MCP_AUTH_KEY]["tokens"]["access_token"]
    body = {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    req = urllib.request.Request(
        MCP_URL,
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            ctype, raw = r.headers.get("Content-Type", ""), r.read().decode()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise SystemExit(
                "Composio MCP returned 401: the stored token expired; make any Composio call in pi to "
                "refresh it, then rerun (the run resumes)"
            ) from e
        raise
    if "event-stream" in ctype:
        msgs = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:") and line[5:].strip()]
    else:
        msgs = [json.loads(raw)]
    msg = msgs[-1]
    if "error" in msg:
        raise RuntimeError(f"MCP error: {msg['error']}")
    return json.loads(msg["result"]["content"][0]["text"])


def to_wav(mp3: Path) -> Path:
    wav = mp3.with_suffix(".wav")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(mp3),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(wav),
        ],
        check=True,
    )
    return wav


def synth_batch(auth_path: Path, cache: Path, batch: list[tuple[str, str]], req_id: int) -> list[dict]:
    """Synthesize one batch in one MCP request and append each clip's record to <cache>/synth.jsonl as soon as
    its wav is written. Every clip of a returned batch is billed, so a download or ffmpeg failure is recorded on
    its clip and the batch goes on; the first such error, or a quota error, is raised after the batch."""
    manifest = cache / "synth.jsonl"
    calls = [
        {
            "tool_slug": "ELEVENLABS_TEXT_TO_SPEECH",
            "arguments": {
                "voice_id": VOICE_ID,
                "model_id": MODEL_ID,
                "text": text,
                "voice_settings": VOICE_SETTINGS,
                "seed": SEED,
                "output_format": OUTPUT_FORMAT,
            },
        }
        for _, text in batch
    ]
    res = mcp_call(
        auth_path,
        "COMPOSIO_MULTI_EXECUTE_TOOL",
        {
            "tools": calls,
            "sync_response_to_workbench": False,
            "thought": "Speech round trip of names: synthesize each name or its IPA with Eleven v4",
        },
        req_id,
    )
    results = {r.get("index", i): r for i, r in enumerate(res.get("data", {}).get("results", []))}
    out = []
    first_error: Exception | None = None
    for i, (key, text) in enumerate(batch):
        r = results.get(i)
        resp = (r or {}).get("response", {})
        url = ((resp.get("data") or {}).get("file") or {}).get("s3url")
        rec = {
            "key": key,
            "text": text,
            "chars": len(text),
            "ok": False,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if not (resp.get("successful") and url):
            err = json.dumps(resp.get("error") or r or res.get("error"), ensure_ascii=False)[:500]
            rec["error"] = err
            if any(w in err.lower() for w in QUOTA_WORDS):
                first_error = first_error or QuotaError(f"ElevenLabs quota/credit error on {text!r}: {err}")
        else:
            mp3 = cache / f"{key}.mp3"
            try:
                with urllib.request.urlopen(url, timeout=120) as f:
                    mp3.write_bytes(f.read())
                to_wav(mp3)
            except Exception as e:
                rec["error"] = f"download or ffmpeg: {e!r}"[:500]
                first_error = first_error or e
            else:
                rec.update(ok=True, file=mp3.name, bytes=mp3.stat().st_size)
        append_jsonl(manifest, rec)
        out.append(rec)
    if first_error is not None:
        raise first_error
    return out


def cmd_synth(args: argparse.Namespace) -> None:
    items = load_items(args)
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = args.cache / "synth.jsonl"
    done = {k for k, r in read_jsonl(manifest).items() if r["ok"]}
    todo: dict[str, str] = {}
    for it in items:
        for arm in ARMS:
            key = clip_key(it["texts"][arm])
            if key not in done:
                todo[key] = it["texts"][arm]
    pending = list(todo.items())
    print(f"{len(items)} rows, {len(pending)} clips to synthesize ({sum(len(t) for _, t in pending)} characters)")
    batches = [pending[i : i + args.batch] for i in range(0, len(pending), args.batch)]
    n_ok = n_err = 0
    stop: BaseException | None = None
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(synth_batch, args.mcp_auth, args.cache, b, i + 10) for i, b in enumerate(batches)]
        for fut in concurrent.futures.as_completed(futs):
            if fut.cancelled():
                continue
            try:
                recs = fut.result()
            except BaseException as e:  # the 401 path raises SystemExit
                if stop is None:
                    stop = e
                    for f in futs:
                        f.cancel()
                    print(f"  stopping on {type(e).__name__}: {e}; waiting for batches already sent", flush=True)
                continue
            n_ok += sum(rec["ok"] for rec in recs)
            n_err += sum(not rec["ok"] for rec in recs)
            print(f"  synthesized {n_ok}, failed {n_err}", flush=True)
    records = read_jsonl(manifest)
    used = sum(r["chars"] for r in records.values() if r["ok"])
    if stop is not None:
        new_ok = sum(1 for k in todo if records.get(k, {}).get("ok"))
        raise SystemExit(
            f"stopped: {stop}\n{new_ok} of {len(pending)} clips synthesized in this run and recorded in {manifest}; "
            f"characters synthesized in this cache so far: {used}. Rerun to synthesize the rest."
        )
    print(f"done: {n_ok} new clips, {n_err} failures; characters synthesized in this cache so far: {used}")


# ---------------------------------------------------------------- recognition: wav2vec2 on CPU


def cmd_recognize(args: argparse.Namespace) -> None:
    import wave

    import numpy as np
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer

    items = load_items(args)
    synth = read_jsonl(args.cache / "synth.jsonl")
    out_path = args.cache / "recognized.jsonl"
    done = read_jsonl(out_path)
    keys = sorted({clip_key(it["texts"][a]) for it in items for a in ARMS})
    todo = [k for k in keys if k not in done and synth.get(k, {}).get("ok")]
    missing = [k for k in keys if not synth.get(k, {}).get("ok")]
    print(f"{len(keys)} clips: {len(todo)} to recognize, {len(missing)} not synthesized")
    if not todo:
        return
    torch.set_num_threads(args.threads)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(RECOGNIZER)
    tok = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(RECOGNIZER, do_phonemize=False)
    model = Wav2Vec2ForCTC.from_pretrained(RECOGNIZER).eval()
    tone_digits = str.maketrans("", "", "0123456789")
    for n, key in enumerate(todo, 1):
        wav = args.cache / f"{key}.wav"
        with wave.open(str(wav), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise SystemExit(f"{wav}: expected 16 kHz mono 16-bit")
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        inputs = fe(audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            ids = model(inputs.input_values).logits.argmax(dim=-1)
        raw = tok.batch_decode(ids)[0]
        append_jsonl(
            out_path,
            {"key": key, "raw": raw, "ipa": raw.translate(tone_digits), "seconds": round(len(audio) / 16000, 3)},
        )
        if n % 50 == 0 or n == len(todo):
            print(f"  recognized {n}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- scoring


def bootstrap_ci(diffs: list[float], n_boot: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)]


def spoke_slash(heard: str, text: str) -> bool:
    """The voice read a delimiting slash aloud as the word "slash" (heard /slaʃ/ or /slæʃ/ not in the input)."""
    h = "".join(heard.split())
    return arm_has_slashes(text) and ("slaʃ" in h or "slæʃ" in h)


def arm_has_slashes(text: str) -> bool:
    return text.startswith("/") and text.endswith("/")


def summarize(scored: list[dict], arms: tuple[str, ...]) -> dict:
    out = {}
    for arm in arms:
        per = [s[arm]["per"] for s in scored]
        by_lang: dict[str, list[float]] = defaultdict(list)
        for s in scored:
            by_lang[s["lang"]].append(s[arm]["per"])
        fid = [s[arm]["fidelity"] for s in scored if s[arm]["fidelity"] is not None]
        out[arm] = {
            "per": round(st.mean(per), 4),
            "per_lang_macro": round(st.mean(st.mean(v) for v in by_lang.values()), 4),
            "em_agnostic": round(st.mean(s[arm]["em"] for s in scored), 4),
            "fidelity_per": round(st.mean(fid), 4) if fid else None,
            "slash_spoken": sum(s[arm]["slash_spoken"] for s in scored),
            "per_by_lang": {k: round(st.mean(v), 4) for k, v in sorted(by_lang.items())},
        }
    return out


def cmd_score(args: argparse.Namespace) -> None:
    items = load_items(args)
    synth = read_jsonl(args.cache / "synth.jsonl")
    rec = read_jsonl(args.cache / "recognized.jsonl")
    scored, missing = [], 0
    for it in items:
        keys = {a: clip_key(it["texts"][a]) for a in ARMS}
        if not all(k in rec for k in keys.values()):
            missing += 1
            continue
        s = {"row": it["row"], "id": it["id"], "name": it["name"], "lang": it["lang"], "gold_ipa": it["gold"]}
        for arm, key in keys.items():
            heard = rec[key]["ipa"]
            per, em = score(heard, it["gold"], agnostic=True)
            fidelity = score(heard, it["inputs"][arm], agnostic=True)[0] if arm in IPA_ARMS else None
            s[arm] = {
                "text": it["texts"][arm],
                "heard": heard,
                "per": per,
                "em": em,
                "fidelity": fidelity,
                "slash_spoken": spoke_slash(heard, it["texts"][arm]),
            }
        scored.append(s)
    if missing:
        print(f"WARNING: {missing} of {len(items)} rows lack a recognized clip for some arm; they are left out")
    if not scored:
        raise SystemExit("nothing to score")

    def comparisons(rows: list[dict]) -> dict:
        res = {}
        for a, b in COMPARISONS:
            d = [s[a]["per"] - s[b]["per"] for s in rows]
            res[f"{a}-{b}"] = {
                "diff": round(st.mean(d), 4),
                "ci95": bootstrap_ci(d, args.n_boot, args.seed),
                "better": sum(x < 0 for x in d),
                "worse": sum(x > 0 for x in d),
                "tied": sum(x == 0 for x in d),
            }
        return res

    no_vi = [s for s in scored if s["lang"] != "vi"]
    used = {k: r for k, r in synth.items() if r["ok"]}
    keys_here = {clip_key(it["texts"][a]) for it in items for a in ARMS}
    summary = {
        "experiment": "speech round trip: Eleven v4 speaks the name (plain spelling or inline IPA), wav2vec2 "
        "recognizes phones, notation-agnostic PER against the gold reading",
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "tts": {
            "provider": "ElevenLabs via Composio MCP",
            "model_id": MODEL_ID,
            "voice_id": VOICE_ID,
            "voice_name": VOICE_NAME,
            "voice_settings": VOICE_SETTINGS,
            "seed": SEED,
            "output_format": OUTPUT_FORMAT,
            "text": "bare name or /IPA/ only, no carrier sentence",
            "clips_for_these_rows": len(keys_here),
            "characters_for_these_rows": sum(used[k]["chars"] for k in keys_here if k in used),
            "characters_synthesized_in_cache": sum(r["chars"] for r in used.values()),
            "failed_calls_in_cache": sum(not r["ok"] for r in synth.values()),
        },
        "recognizer": {
            "model": RECOGNIZER,
            "device": "cpu",
            "decoding": "greedy CTC",
            "postprocessing": "tone digits stripped (recognizers.py); no stress tokens in vocabulary",
        },
        "scoring": {
            "metric": "ipa_metrics.score agnostic PER, gold = score.py's reading per id",
            "fidelity": "PER of recognized phones against the arm's own input IPA",
            "bootstrap": f"paired over rows, {args.n_boot} resamples, percentile, seed {args.seed}",
        },
        "inputs": {
            "check_set": str(args.check_set),
            "ours": f"{args.ours} (variant untagged, v1.1 (a))",
            "fable": str(args.fable),
        },
        "pilot": args.pilot or None,
        "n_rows": len(scored),
        "n_rows_without_vi": len(no_vi),
        "arms": summarize(scored, ARMS),
        "comparisons": comparisons(scored),
        "arms_without_vi": {a: v["per"] for a, v in summarize(no_vi, ARMS).items()},
        "comparisons_without_vi": comparisons(no_vi),
    }
    print(
        f"{'arm':8s}{'PER':>8s}{'PER/lang':>10s}{'EM agn':>8s}{'fidelity':>10s}{'slash':>7s}  "
        + " ".join(f"{k:>6s}" for k in summary["arms"]["plain"]["per_by_lang"])
    )
    for arm, v in summary["arms"].items():
        fid = "-" if v["fidelity_per"] is None else f"{v['fidelity_per']:.3f}"
        print(
            f"{arm:8s}{v['per']:>8.3f}{v['per_lang_macro']:>10.3f}{100 * v['em_agnostic']:>7.1f}%{fid:>10s}"
            f"{v['slash_spoken']:>7d}  " + " ".join(f"{x:>6.3f}" for x in v["per_by_lang"].values())
        )
    for k, v in summary["comparisons"].items():
        w = summary["comparisons_without_vi"][k]
        print(
            f"{k:12s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  better/worse/tied "
            f"{v['better']}/{v['worse']}/{v['tied']}   without vi {w['diff']:+.3f} [{w['ci95'][0]:+.3f}, "
            f"{w['ci95'][1]:+.3f}]"
        )
    print(
        f"rows {len(scored)}; characters for these rows {summary['tts']['characters_for_these_rows']}; "
        f"in cache {summary['tts']['characters_synthesized_in_cache']}"
    )
    for s in scored[: args.show]:
        print(f"\n{s['lang']} {s['name']}  gold {s['gold_ipa']}")
        for arm in ARMS:
            print(f"  {arm:6s} in {s[arm]['text']:24s} heard {s[arm]['heard']:28s} PER {s[arm]['per']:.2f}")
    if args.out:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if args.rows_out:
        with args.rows_out.open("w", encoding="utf-8") as f:
            for s in scored:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("synth", "recognize", "score"))
    p.add_argument("--check-set", type=Path, default=LOGS / "check_set.jsonl")
    p.add_argument("--ours", type=Path, default=LOGS / "runs/pred_v1.1-mix-r64-ck1704.jsonl")
    p.add_argument("--fable", type=Path, default=LOGS / "pred_claude-fable-5.2-9shot-retrieved.jsonl")
    p.add_argument("--cache", type=Path, default=LOGS / f"tts/{MODEL_ID}-{VOICE_ID}")
    p.add_argument("--pilot", type=int, default=0, help="only the first N names, round-robin over languages")
    p.add_argument("--mcp-auth", type=Path, default=Path.home() / ".pi/agent/mcp-auth.json")
    p.add_argument("--batch", type=int, default=10, help="TTS calls per COMPOSIO_MULTI_EXECUTE_TOOL request")
    p.add_argument("--workers", type=int, default=3, help="concurrent MCP requests")
    p.add_argument("--threads", type=int, default=6, help="torch CPU threads for recognition")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", type=int, default=0, help="print the first N scored rows")
    p.add_argument("--out", type=Path, help="summary JSON")
    p.add_argument("--rows-out", type=Path, help="per-row JSONL (keep it under the logs directory)")
    args = p.parse_args()
    {"synth": cmd_synth, "recognize": cmd_recognize, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
