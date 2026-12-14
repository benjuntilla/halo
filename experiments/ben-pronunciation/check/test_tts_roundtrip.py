"""Unit tests for tts_roundtrip.py's offline helpers (no network, no recognizer).

python3 -m unittest discover -s check -p 'test_tts_roundtrip.py'
"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tts_roundtrip
from tts_roundtrip import bootstrap_ci, clip_key, pilot_items, spoke_slash


class SpokeSlashTest(unittest.TestCase):
    def test_slash_heard_on_ipa_input(self):
        self.assertTrue(spoke_slash("s l æ ʃ f ɚ ɹ iː d ɐ", "/farida/"))

    def test_plain_input_never_counts(self):
        self.assertFalse(spoke_slash("s l a ʃ", "Slash"))

    def test_clean_ipa_clip(self):
        self.assertFalse(spoke_slash("m a ħ m uː d", "/maħmuːd/"))


class PilotItemsTest(unittest.TestCase):
    def test_round_robin_over_languages_skips_repeated_ids(self):
        items = [
            {"id": "de:a", "lang": "de"},
            {"id": "de:a", "lang": "de"},
            {"id": "de:b", "lang": "de"},
            {"id": "fr:c", "lang": "fr"},
            {"id": "fr:d", "lang": "fr"},
        ]
        self.assertEqual([it["id"] for it in pilot_items(items, 3)], ["de:a", "fr:c", "de:b"])


class HelpersTest(unittest.TestCase):
    def test_clip_key_depends_on_text(self):
        self.assertEqual(clip_key("/a/"), clip_key("/a/"))
        self.assertNotEqual(clip_key("/a/"), clip_key("a"))

    def test_bootstrap_ci_brackets_the_mean_and_is_seeded(self):
        diffs = [-0.2, 0.0, -0.1, 0.1, -0.3, 0.0]
        lo, hi = bootstrap_ci(diffs, 2000, 0)
        self.assertLessEqual(lo, sum(diffs) / len(diffs))
        self.assertGreaterEqual(hi, sum(diffs) / len(diffs))
        self.assertEqual([lo, hi], bootstrap_ci(diffs, 2000, 0))


class _Body:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return b"mp3"


class SynthFailureTest(unittest.TestCase):
    def test_batch_records_every_billed_clip_before_raising_a_download_error(self):
        results = [
            {"index": i, "response": {"successful": True, "data": {"file": {"s3url": f"u{i}"}}}} for i in range(3)
        ]

        def urlopen(url, timeout):
            if url == "u1":
                raise TimeoutError("s3")
            return _Body()

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(tts_roundtrip, "mcp_call", return_value={"data": {"results": results}}),
            mock.patch.object(tts_roundtrip.urllib.request, "urlopen", urlopen),
            mock.patch.object(tts_roundtrip, "to_wav"),
        ):
            cache = Path(tmp)
            with self.assertRaises(TimeoutError):
                tts_roundtrip.synth_batch(cache / "auth.json", cache, [("k0", "a"), ("k1", "b"), ("k2", "c")], 10)
            recs = [json.loads(line) for line in (cache / "synth.jsonl").read_text().splitlines()]
        self.assertEqual([(r["key"], r["ok"]) for r in recs], [("k0", True), ("k1", False), ("k2", True)])
        self.assertIn("TimeoutError", recs[1]["error"])

    def test_synth_stops_sending_batches_after_a_failed_request(self):
        calls = []

        def failing_batch(auth_path, cache, batch, req_id):
            calls.append(req_id)
            raise RuntimeError("MCP 502")

        items = [{"texts": {arm: f"{arm}-{i}" for arm in tts_roundtrip.ARMS}} for i in range(2)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(tts_roundtrip, "load_items", return_value=items),
            mock.patch.object(tts_roundtrip, "synth_batch", failing_batch),
        ):
            args = argparse.Namespace(cache=Path(tmp), batch=1, workers=1, mcp_auth=Path(tmp) / "auth.json")
            with self.assertRaises(SystemExit) as stopped:
                tts_roundtrip.cmd_synth(args)
        # Eight one-clip batches: the failure stops every batch not yet sent (one may already have started).
        self.assertLessEqual(len(calls), 2)
        self.assertIn("MCP 502", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
