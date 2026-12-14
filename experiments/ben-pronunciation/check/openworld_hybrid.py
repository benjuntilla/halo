"""Evaluate the open-world routed hybrid on the 600-row Wikipedia+say-my-name held-out set.

Routing rule: take an LLM's tag-free prediction on each held-out row. If a G2P back end
(--g2p, from specialist_baselines.py) covers its predicted `language`, replace `ipa` with that
back end's output for the name in that language (leaving `english_ipa` and `english_respell`
unchanged). For every other language, keep the LLM's own `ipa`. byt5
(saraelhark/say-my-name-byt5-small) and epitran cover the check set's 8 languages (ar, de, es,
fr, it, pl, tr, vi); transphone covers every ISO 639-1 code, through its nearest trained
languages when it has no model of its own.

Reports overall metrics (via eval/run_eval.py's score_rows), per-stratum ipa PER
(place/wikipedia, person/wikipedia, person/say-my-name), and the subset clean of
say-my-name train.tsv overlap (via eval/contamination.py).

  python3 experiments/ben-pronunciation/check/openworld_hybrid.py \
      --eval-file /home/ben/halo-logs/pron/dataset/test.jsonl \
      --smn-train /home/ben/halo-logs/pron/train.tsv \
      --out-dir /home/ben/halo-logs/pron/specialists/openworld \
      --byt5-python /tmp/lxv/bin/python --g2p byt5 epitran transphone \
      --preds v1.1a=/home/ben/halo-logs/pron/v21/heldout/heldout_v1.1a-ck1704.jsonl \
              v2=/home/ben/halo-logs/pron/v2/heldout/heldout_v2-ck3789.jsonl \
              v2.1=/home/ben/halo-logs/pron/v21/heldout/heldout_v21-ck4493.jsonl \
              gemini=/home/ben/halo-logs/pron/v2/runs/heldout_gemini-4-carbon.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "check"))
sys.path.insert(0, str(ROOT / "eval"))

LANGS = ["ar", "de", "es", "fr", "it", "pl", "tr", "vi"]
LANG_SET = set(LANGS)


def _infer_pairs(g2p: str, in_json: Path, out_json: Path) -> None:
    """Run one back end on the (lang, name) pairs it covers; write [lang, name, ipa] triples."""
    from specialist_baselines import G2P, transphone_knows

    covers = transphone_knows if g2p == "transphone" else LANG_SET.__contains__
    pairs = [(lang, n) for lang, n in json.loads(in_json.read_text(encoding="utf-8")) if covers(lang)]
    ipas = G2P[g2p]([n for _, n in pairs], [lang for lang, _ in pairs])
    out_json.write_text(json.dumps([[lang, n, ipa] for (lang, n), ipa in zip(pairs, ipas)], ensure_ascii=False),
                        encoding="utf-8")


def route(rows: list[dict], preds: list[dict], cache: dict[tuple[str, str], str]) -> tuple[list[dict], int]:
    """Return routed predictions and count of rows routed to the back end behind `cache`."""
    routed: list[dict] = []
    n_routed = 0
    for row, pred in zip(rows, preds, strict=True):
        lang = (pred.get("language") or "")[:2]
        if (lang, row["name"]) in cache:
            n_routed += 1
            p = dict(pred)
            p["ipa"] = cache[(lang, row["name"])]
            routed.append(p)
        else:
            routed.append(pred)
    return routed, n_routed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--infer-only", nargs=3, metavar=("G2P", "IN_JSON", "OUT_JSON"), help=argparse.SUPPRESS)
    p.add_argument("--eval-file", type=Path)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smn-train", type=Path, help="say-my-name train.tsv for overlap check")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--byt5-python", default=sys.executable,
                   help="python executable with torch+transformers (and epitran/transphone for those back ends)")
    p.add_argument("--g2p", nargs="+", choices=["byt5", "epitran", "transphone"], default=["byt5"])
    p.add_argument("--preds", nargs="+", metavar="NAME=HELDOUT_JSONL")
    args = p.parse_args()

    if args.infer_only:
        _infer_pairs(args.infer_only[0], Path(args.infer_only[1]), Path(args.infer_only[2]))
        return

    import contamination as C
    import run_eval as RE

    all_rows = [json.loads(l) for l in args.eval_file.open(encoding="utf-8") if l.strip()]
    rows = RE.sample_rows(all_rows, args.n, args.seed, ["kind", "source"])

    smn_names = [r["name"] for r in csv.DictReader(args.smn_train.open(encoding="utf-8"), delimiter="\t")]
    smn_idx = C.HeldOutNames(smn_names)
    clean_mask = [smn_idx.match(r["name"]) is None for r in rows]
    clean_rows = [r for r, ok in zip(rows, clean_mask) if ok]

    loaded: list[tuple[str, list[dict]]] = []
    needed: set[tuple[str, str]] = set()
    for spec in args.preds:
        name, path = spec.split("=", 1)
        preds = [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]
        if len(preds) != len(rows) or any(r["name"] != pr["name"] for r, pr in zip(rows, preds)):
            raise SystemExit(f"{name}: prediction rows do not match sampled eval rows")
        loaded.append((name, preds))
        for r, pr in zip(rows, preds):
            lang = (pr.get("language") or "")[:2]
            if lang:
                needed.add((lang, r["name"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    in_json = args.out_dir / "_pairs.json"
    in_json.write_text(json.dumps(sorted(needed), ensure_ascii=False), encoding="utf-8")
    caches: dict[str, dict[tuple[str, str], str]] = {}
    for g2p in args.g2p:
        out_json = args.out_dir / f"_{g2p}_ipas.json"
        print(f"Running {g2p} on the (lang, name) pairs it covers among {len(needed)}...")
        subprocess.run([args.byt5_python, str(Path(__file__).resolve()), "--infer-only", g2p, str(in_json),
                        str(out_json)], check=True)
        caches[g2p] = {(lang, n): ipa for lang, n, ipa in json.loads(out_json.read_text(encoding="utf-8"))}

    results: dict[str, dict] = {}
    print()
    hdr = (
        f"{'system':18s} {'routed':>7s} {'all PER':>8s} {'all EM':>7s} "
        f"{'place/w':>8s} {'pers/w':>8s} {'pers/s':>8s} {'clean(' + str(len(clean_rows)) + ')':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, preds in loaded:
        runs = [(name, preds, 0)]
        for g2p, cache in caches.items():
            routed, n_routed = route(rows, preds, cache)
            runs.append((f"{name}+{g2p}", routed, n_routed))
            with (args.out_dir / f"heldout_{name}+{g2p}.jsonl").open("w", encoding="utf-8") as f:
                for pr in routed:
                    f.write(json.dumps(pr, ensure_ascii=False) + "\n")
        for tag, ps, nr in runs:
            s_all = RE.score_rows(rows, ps)
            clean_ps = [pr for pr, ok in zip(ps, clean_mask) if ok]
            s_clean = RE.score_rows(clean_rows, clean_ps)
            st = s_all["ipa_per_by_stratum"]
            print(
                f"{tag:18s} {nr:>7d} {s_all['ipa_per']['mean']:>8.3f} {100*s_all['ipa_em']['mean']:>6.1f}% "
                f"{st['place/wikipedia']['mean']:>8.3f} {st['person/wikipedia']['mean']:>8.3f} "
                f"{st['person/say-my-name']['mean']:>8.3f} {s_clean['ipa_per']['mean']:>10.3f}"
            )
            results[tag] = {"routed": nr, "all": s_all, "clean_of_smn_train": s_clean}
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
