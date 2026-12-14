"""Score Day-1 check predictions: PER and exact match (strict and notation-agnostic), language accuracy,
averaged per name and per language.

  python3 score.py --check-set check_set.jsonl pred_*.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from ipa_metrics import score


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-set", type=Path, required=True)
    p.add_argument("preds", type=Path, nargs="+")
    args = p.parse_args()
    gold = {r["id"]: r for r in (json.loads(l) for l in args.check_set.open(encoding="utf-8"))}

    print(f"{'system':28s}{'variant':10s}{'PER/name':>10s}{'PER/lang':>10s}{'EM agn':>8s}{'EM strict':>10s}{'lang acc':>9s}{'parsed':>8s}")
    for path in args.preds:
        by_variant: dict[str, list[dict]] = defaultdict(list)
        for line in path.open(encoding="utf-8"):
            pr = json.loads(line)
            by_variant[pr["variant"]].append(pr)
        for variant, preds in sorted(by_variant.items()):
            per_lang: dict[str, list[float]] = defaultdict(list)
            per, em_a, em_s, lang_ok, parsed = [], [], [], [], []
            for pr in preds:
                g = gold[pr["id"]]
                pa, ea = score(pr.get("ipa"), g["ipa"], agnostic=True)
                _, es = score(pr.get("ipa"), g["ipa"], agnostic=False)
                per.append(pa); em_a.append(ea); em_s.append(es)
                per_lang[g["lang"]].append(pa)
                parsed.append(bool(pr.get("ipa")))
                lang_ok.append((pr.get("language") or "")[:2] == g["lang"])
            per_lang_mean = st.mean(st.mean(v) for v in per_lang.values())
            print(f"{path.stem.removeprefix('pred_'):28s}{variant:10s}{st.mean(per):>10.3f}{per_lang_mean:>10.3f}"
                  f"{100*st.mean(em_a):>7.1f}%{100*st.mean(em_s):>9.1f}%{100*st.mean(lang_ok):>8.1f}%{100*st.mean(parsed):>7.0f}%")


if __name__ == "__main__":
    main()
