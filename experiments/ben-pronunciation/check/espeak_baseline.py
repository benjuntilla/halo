"""espeak-ng baseline for the Day-1 check: rule-based G2P with the true language voice (tagged) and with
the English voice (untagged, i.e. what a default English TTS front end would do with the name).

  python3 espeak_baseline.py --check-set check_set.jsonl --out pred_espeak.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def espeak_ipa(name: str, voice: str) -> str:
    res = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", voice, name], capture_output=True, text=True, check=True)
    return " ".join(res.stdout.split())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-set", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(l) for l in args.check_set.open(encoding="utf-8")]
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            for variant, voice in (("tagged", r["lang"]), ("untagged", "en")):
                pred = {"id": r["id"], "variant": variant, "ipa": espeak_ipa(r["name"], voice), "language": voice}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    print(f"wrote {2 * len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
