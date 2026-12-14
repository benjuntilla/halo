"""Unit tests of eval/run_eval.py: the stratified sample, the v2 gold answer, the metrics, and the OpenAI-compatible
path end to end against a local stub server.

Run from experiments/ben-pronunciation/eval:
  python3 -m unittest test_run_eval -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import run_eval as r  # noqa: E402
from make_sft import answer_v2  # noqa: E402

RUN_EVAL = Path(__file__).resolve().parent / "run_eval.py"


def row(
    name: str,
    kind: str,
    source: str,
    lang: str | None,
    native: str | None,
    english: str | None = None,
    respell: str | None = None,
) -> dict:
    return {
        "name": name,
        "kind": kind,
        "source": source,
        "native_lang": lang,
        "native_ipa": native,
        "english_ipa": english,
        "english_respell": respell,
    }


ROWS = [
    row("Nelfurt", "place", "wikipedia", "de", "ˈnɛlfʊʁt"),
    row("Fentilora", "place", "wikipedia", None, None, "ˌfɛntɪˈlɔːrə", "FEN-ti-LOR-ə"),
    row("Vessyne", "place", "wikipedia", "fr", "vesin", "ˈvɛsɪn", "VESS-inn"),
    row("Trewosz", "person", "say-my-name", "pl", "ˈtrɛvɔʂ"),
]


class GoldAndSampleTest(unittest.TestCase):
    def test_gold_of_english_only_and_check_set_rows(self) -> None:
        self.assertEqual(r.gold(ROWS[1])["language"], "en")
        self.assertEqual(r.gold(ROWS[1])["ipa"], "ˌfɛntɪˈlɔːrə")
        self.assertIsNone(r.gold(ROWS[1])["native_ipa"])
        check = r.gold({"name": "Névoï", "lang": "fr", "ipa": "nevoi"})
        self.assertEqual((check["language"], check["ipa"], check["english_ipa"]), ("fr", "nevoi", None))

    def test_sample_is_seeded_and_balanced(self) -> None:
        rows = [row(f"p{i}", "place", "wikipedia", "fr", "x") for i in range(50)]
        rows += [row(f"s{i}", "person", "say-my-name", "pl", "x") for i in range(50)]
        a = r.sample_rows(rows, 11, 0, ["kind", "source"])
        self.assertEqual(a, r.sample_rows(rows, 11, 0, ["kind", "source"]))
        self.assertNotEqual(a, r.sample_rows(rows, 11, 1, ["kind", "source"]))
        self.assertEqual(sorted(x["kind"] for x in a).count("person"), 6)
        self.assertEqual(r.sample_rows(rows, 0, 0, ["kind"]), rows)


class ScoreRowsTest(unittest.TestCase):
    def test_perfect_and_missing_answers(self) -> None:
        perfect = [r.gold(x) for x in ROWS]
        perfect[1] = {"language": "en", "ipa": "ˌfɛntɪˈlɔːrə", "english_ipa": None, "english_respell": "FEN-ti-LOR-ə"}
        s = r.score_rows(ROWS, perfect)
        self.assertEqual(s["ipa_per"]["mean"], 0.0)
        self.assertEqual(s["native_per"]["n"], 3)
        # An English-only reading answered as language "en" scores as the English reading.
        self.assertEqual((s["english_per"]["mean"], s["english_per"]["n"]), (0.0, 2))
        self.assertEqual(s["language_acc"]["mean"], 1.0)
        self.assertEqual((s["respell_em"]["mean"], s["respell_em"]["n"]), (1.0, 2))
        missing = r.score_rows(ROWS, [{"ipa": None, "language": None} for _ in ROWS])
        self.assertEqual((missing["ipa_per"]["mean"], missing["respell_cer"]["mean"]), (1.0, 1.0))

    def test_respell_cer(self) -> None:
        pred = {"ipa": "vesin", "language": "fr", "english_ipa": "ˈvɛsɪn", "english_respell": "VESS-in"}
        s = r.score_rows([ROWS[2]], [pred])
        self.assertAlmostEqual(s["respell_cer"]["mean"], 1 / 8)
        self.assertEqual(s["english_em"]["mean"], 1.0)


class _Stub(BaseHTTPRequestHandler):
    """Answers every chat request with the gold v2 answer of the name in its last message."""

    answers: dict[str, str] = {}

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = body["messages"][-1]["content"].removeprefix("Name: ")
        reply = json.dumps({"choices": [{"message": {"content": self.answers[name]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args: object) -> None:
        pass


class OpenAICompatibleCommandTest(unittest.TestCase):
    def test_command_scores_a_server(self) -> None:
        _Stub.answers = {x["name"]: json.dumps(answer_v2(x), ensure_ascii=False) for x in ROWS}
        server = HTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                eval_file = Path(tmp) / "test.jsonl"
                eval_file.write_text("".join(json.dumps(x) + "\n" for x in ROWS), encoding="utf-8")
                summary = Path(tmp) / "summary.json"
                out = subprocess.run(
                    [
                        sys.executable,
                        str(RUN_EVAL),
                        "--eval-file",
                        str(eval_file),
                        "--n",
                        "0",
                        "--model",
                        "stub",
                        "--base-url",
                        f"http://127.0.0.1:{server.server_port}/v1",
                        "--summary",
                        str(summary),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                s = json.loads(summary.read_text(encoding="utf-8"))
        finally:
            server.shutdown()
            server.server_close()
        self.assertIn("| ipa_per | 0.000 | 4 |", out.stdout)
        self.assertEqual((s["respell_em"]["mean"], s["language_acc"]["mean"]), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
