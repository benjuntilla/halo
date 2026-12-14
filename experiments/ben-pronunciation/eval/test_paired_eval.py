"""Unit tests of eval/paired_eval.py: row pairing, paired differences and counts, the bootstrap CI, failures, and
the command's exit code.

Run from experiments/ben-pronunciation/eval:
  python3 -m unittest test_paired_eval -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_eval as pe  # noqa: E402
import run_eval as r  # noqa: E402
from test_run_eval import ROWS  # noqa: E402

PAIRED_EVAL = Path(__file__).resolve().parent / "paired_eval.py"


def out_rows(preds: list[dict]) -> list[dict]:
    """run_eval.py --out lines for ROWS with these parsed answers."""
    return [
        {"name": row["name"], "gold": r.gold(row), "raw": json.dumps(p), **p}
        for row, p in zip(ROWS, preds, strict=True)
    ]


PERFECT = [r.gold(x) for x in ROWS]
PERFECT[1] = {"language": "en", "ipa": "ˌfɛntɪˈlɔːrə", "english_ipa": None, "english_respell": "FEN-ti-LOR-ə"}
MISSING = [{"ipa": None, "language": None} for _ in ROWS]


class PairedSummaryTest(unittest.TestCase):
    def test_tuned_better_on_every_row(self) -> None:
        s = pe.paired_summary(out_rows(MISSING), out_rows(PERFECT), n_boot=200)
        per = s["metrics"]["ipa_per"]
        self.assertEqual((per["base"], per["tuned"], per["diff"]), (1.0, 0.0, -1.0))
        self.assertEqual((per["better"], per["worse"], per["tied"], per["rows"]), (4, 0, 0, 4))
        self.assertEqual(per["ci95"], [-1.0, -1.0])
        # Higher is better for EM and accuracy: a gain counts as better.
        acc = s["metrics"]["language_acc"]
        self.assertEqual((acc["diff"], acc["better"], acc["worse"]), (1.0, 4, 0))
        # Metrics are paired only over rows with that gold reading.
        self.assertEqual(s["metrics"]["native_per"]["rows"], 3)
        self.assertEqual(s["metrics"]["respell_em"]["rows"], 2)
        self.assertEqual(s["failures"]["base"], {"unparsed": 4, "empty": 0, "rows": 4, "rate": 1.0})
        self.assertEqual(s["failures"]["tuned"]["unparsed"], 0)
        self.assertIn("| ipa_per | 1.000 | 0.000 | -1.000 [-1.000, -1.000] | 4 / 0 / 0 | 4 |", pe.render_paired(s))

    def test_identical_sides_tie(self) -> None:
        s = pe.paired_summary(out_rows(PERFECT), out_rows(PERFECT), n_boot=200)
        for m in s["metrics"].values():
            self.assertEqual((m["diff"], m["better"], m["worse"], m["ci95"]), (0.0, 0, 0, [0.0, 0.0]))

    def test_mismatched_rows_fail(self) -> None:
        base, tuned = out_rows(PERFECT), out_rows(PERFECT)
        tuned[2]["gold"] = dict(tuned[2]["gold"], ipa="pari")
        with self.assertRaisesRegex(ValueError, "row 2 differs"):
            pe.paired_summary(base, tuned)
        with self.assertRaisesRegex(ValueError, "4 rows, tuned 3"):
            pe.paired_summary(base, tuned[:3])

    def test_bootstrap_ci_is_seeded_and_brackets_the_mean(self) -> None:
        diffs = [-0.5, 0.0, 0.25, -0.25, 0.0, -1.0, 0.5, 0.0]
        lo, hi = pe.bootstrap_ci(diffs, 2000, seed=0)
        self.assertEqual((lo, hi), pe.bootstrap_ci(diffs, 2000, seed=0))
        self.assertLess(lo, sum(diffs) / len(diffs))
        self.assertGreater(hi, sum(diffs) / len(diffs))

    def test_empty_reply_counts_as_failure(self) -> None:
        rows = out_rows(MISSING)
        rows[0]["raw"] = "  "
        self.assertEqual(pe.failures(rows)["empty"], 1)


class CommandTest(unittest.TestCase):
    def run_command(self, base: list[dict], tuned: list[dict]) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, rows in (("base", base), ("tuned", tuned)):
                path = Path(tmp) / f"{name}.jsonl"
                path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                paths.append(path)
            summary = Path(tmp) / "paired.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(PAIRED_EVAL),
                    "--base",
                    str(paths[0]),
                    "--tuned",
                    str(paths[1]),
                    "--n-boot",
                    "100",
                    "--summary",
                    str(summary),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(summary.read_text(encoding="utf-8"))["rows"], 4)
            return res

    def test_exit_zero_without_failures(self) -> None:
        res = self.run_command(out_rows(PERFECT), out_rows(PERFECT))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("tuned failures: 0 of 4 replies unparsed (0.00%), 0 empty", res.stdout)

    def test_exit_one_above_failure_rate(self) -> None:
        res = self.run_command(out_rows(MISSING), out_rows(PERFECT))
        self.assertEqual(res.returncode, 1)
        self.assertIn("failure rate above 2%: base", res.stderr)


if __name__ == "__main__":
    unittest.main()
