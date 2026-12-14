"""Paired tuned - base comparison of two eval/run_eval.py --out files scored on the same rows.

Each row is re-scored from its stored gold and parsed answer with run_eval.row_metrics, so both files must hold
the same names and golds in the same order (the same --eval-file, --n and --seed). For every metric it prints the
base and tuned means, the paired mean difference tuned - base with a percentile bootstrap 95% CI over rows, and
how many rows the tuned model did better / worse / the same on (lower is better for PER and CER). Failures are
replies with no parsed "ipa" and empty replies; the command exits 1 when either side's failure rate is above
--max-failure-rate.

  python3 eval/paired_eval.py --base /tmp/base.jsonl --tuned /tmp/tuned.jsonl --summary /tmp/paired.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from run_eval import row_metrics

METRICS = (
    "ipa_per",
    "ipa_em",
    "language_acc",
    "native_per",
    "native_em",
    "english_per",
    "english_em",
    "respell_em",
    "respell_cer",
)


def lower_is_better(metric: str) -> bool:
    return metric.endswith(("_per", "_cer"))


def bootstrap_ci(diffs: list[float], n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile 95% CI of the mean of diffs, resampling rows with replacement."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def failures(rows: list[dict]) -> dict:
    unparsed = sum(r.get("ipa") is None for r in rows)
    empty = sum(not (r.get("raw") or "").strip() for r in rows)
    return {"unparsed": unparsed, "empty": empty, "rows": len(rows), "rate": unparsed / len(rows)}


def paired_summary(base: list[dict], tuned: list[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    """Per-metric base and tuned means, tuned - base with its CI and better/worse/tied counts, and failures."""
    if len(base) != len(tuned):
        raise ValueError(f"base has {len(base)} rows, tuned {len(tuned)}")
    for i, (b, t) in enumerate(zip(base, tuned, strict=True)):
        if (b["name"], b["gold"]) != (t["name"], t["gold"]):
            raise ValueError(f"row {i} differs: base {b['name']!r}, tuned {t['name']!r}")
    base_m = [row_metrics(r["gold"], r) for r in base]
    tuned_m = [row_metrics(r["gold"], r) for r in tuned]
    metrics = {}
    for key in METRICS:
        pairs = [(float(b[key]), float(t[key])) for b, t in zip(base_m, tuned_m, strict=True) if key in b]
        if not pairs:
            continue
        diffs = [t - b for b, t in pairs]
        sign = -1 if lower_is_better(key) else 1
        lo, hi = bootstrap_ci(diffs, n_boot, seed)
        metrics[key] = {
            "rows": len(pairs),
            "base": statistics.mean(b for b, _ in pairs),
            "tuned": statistics.mean(t for _, t in pairs),
            "diff": statistics.mean(diffs),
            "ci95": [lo, hi],
            "better": sum(sign * d > 0 for d in diffs),
            "worse": sum(sign * d < 0 for d in diffs),
            "tied": sum(d == 0 for d in diffs),
        }
    return {
        "rows": len(base),
        "bootstrap": {"resamples": n_boot, "seed": seed, "ci": "percentile 95%, paired over rows"},
        "metrics": metrics,
        "failures": {"base": failures(base), "tuned": failures(tuned)},
    }


def render_paired(summary: dict) -> str:
    def fmt(key: str, value: float) -> str:
        return f"{value:.3f}" if lower_is_better(key) else f"{100 * value:.1f}%"

    def signed(key: str, value: float) -> str:
        return f"{value:+.3f}" if lower_is_better(key) else f"{100 * value:+.1f} pt"

    lines = [
        f"Paired tuned - base, {summary['rows']} rows (bootstrap {summary['bootstrap']['resamples']} resamples)",
        "| metric | base | tuned | tuned - base [95% CI] | better / worse / tied | rows |",
        "|---|---|---|---|---|---|",
    ]
    for key, m in summary["metrics"].items():
        lo, hi = m["ci95"]
        lines.append(
            f"| {key} | {fmt(key, m['base'])} | {fmt(key, m['tuned'])} | {signed(key, m['diff'])} "
            f"[{signed(key, lo)}, {signed(key, hi)}] | {m['better']} / {m['worse']} / {m['tied']} | {m['rows']} |"
        )
    for side, f in summary["failures"].items():
        lines.append(
            f"{side} failures: {f['unparsed']} of {f['rows']} replies unparsed ({100 * f['rate']:.2f}%), "
            f"{f['empty']} empty"
        )
    return "\n".join(lines)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", type=Path, required=True, help="run_eval.py --out of the base model")
    p.add_argument("--tuned", type=Path, required=True, help="run_eval.py --out of base + adapter, same rows")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    p.add_argument("--max-failure-rate", type=float, default=0.02, help="exit 1 above this unparsed rate")
    p.add_argument("--summary", type=Path, help="write the paired summary as JSON")
    args = p.parse_args()

    summary = paired_summary(read_jsonl(args.base), read_jsonl(args.tuned), args.n_boot, args.seed)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_paired(summary))  # noqa: T201
    over = [side for side, f in summary["failures"].items() if f["rate"] > args.max_failure_rate]
    if over:
        raise SystemExit(f"failure rate above {args.max_failure_rate:.0%}: {', '.join(over)}")


if __name__ == "__main__":
    main()
