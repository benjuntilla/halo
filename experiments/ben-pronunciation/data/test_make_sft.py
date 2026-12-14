"""Unit tests of data/make_sft.py's v2 answers and language cap.

Run from experiments/ben-pronunciation/data:
  python3 -m unittest test_make_sft -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "check"))
from answers import parse_answer  # noqa: E402
from make_sft import answer_v2, cap_languages, sft_row  # noqa: E402


def merged(
    name: str,
    lang: str | None,
    native: str | None,
    english: str | None = None,
    respell: str | None = None,
    source: str = "wikipedia",
) -> dict:
    return {
        "name": name,
        "native_lang": lang,
        "native_ipa": native,
        "english_ipa": english,
        "english_respell": respell,
        "kind": "place",
        "source": source,
    }


class AnswerV2Test(unittest.TestCase):
    def test_native_only_both_and_english_only(self) -> None:
        self.assertEqual(
            answer_v2(merged("Nelfurt", "de", "ˈnɛlfʊʁt")), {"language": "de", "ipa": "ˈnɛlfʊʁt", "english": None}
        )
        self.assertEqual(
            answer_v2(merged("Vessyne", "fr", "vesin", "ˈvɛsɪn", "VESS-inn")),
            {"language": "fr", "ipa": "vesin", "english": {"ipa": "ˈvɛsɪn", "respell": "VESS-inn"}},
        )
        self.assertEqual(
            answer_v2(merged("Fentilora", None, None, "ˌfɛntɪˈlɔːrə")),
            {"language": "en", "ipa": "ˌfɛntɪˈlɔːrə", "english": {"ipa": "ˌfɛntɪˈlɔːrə", "respell": None}},
        )
        self.assertIsNone(answer_v2(merged("Zevuno", "fr", None)))

    def test_fill_respell_only_where_the_source_has_none(self) -> None:
        self.assertEqual(
            answer_v2(merged("Ravulo", "fr", "ʁavylo", "rəˈvuːloʊ"), fill_respell=True)["english"],
            {"ipa": "rəˈvuːloʊ", "respell": "rə-VOO-loh"},
        )
        self.assertEqual(
            answer_v2(merged("Vessyne", "fr", "vesin", "ˈvɛsɪn", "VESS-inn"), fill_respell=True)["english"]["respell"],
            "VESS-inn",
        )
        self.assertIsNone(answer_v2(merged("Nelfurt", "de", "ˈnɛlfʊʁt"), fill_respell=True)["english"])

    def test_answer_round_trips_through_the_check_parser(self) -> None:
        row = sft_row(
            merged("Vessyne", "fr", "vesin", "ˈvɛsɪn", "VESS-inn"),
            answer_v2(merged("Vessyne", "fr", "vesin", "ˈvɛsɪn", "VESS-inn")),
        )
        self.assertEqual(list(json.loads(row["messages"][-1]["content"])), ["language", "ipa", "english"])
        self.assertEqual(
            parse_answer(row["messages"][-1]["content"]),
            {"ipa": "vesin", "language": "fr", "english_ipa": "ˈvɛsɪn", "english_respell": "VESS-inn"},
        )


class CapLanguagesTest(unittest.TestCase):
    def rows(self) -> list[dict]:
        specs = (
            [merged(f"fr{i}", "fr", "x") for i in range(12)]
            + [merged("frsmn", "fr", "x", source="say-my-name"), merged("fren", "fr", "x", "y")]
            + [merged(f"de{i}", "de", "x") for i in range(3)]
            + [merged(f"en{i}", None, None, "y") for i in range(3)]
        )
        return [sft_row(r, answer_v2(r)) for r in specs]

    def test_capped_language_keeps_exempt_rows_and_fits_the_share(self) -> None:
        kept, lost = cap_languages(self.rows(), 0.4, seed=42)
        fr = [r["name"] for r in kept if r["native_lang"] == "fr"]
        self.assertIn("frsmn", fr)
        self.assertIn("fren", fr)
        # N = 3 de + 3 en + fr quota; the fixed point is N = 10 with fr at floor(0.4 * 10) = 4.
        self.assertEqual((len(kept), len(fr), lost), (10, 4, {"fr": 10}))
        self.assertLessEqual(len(fr), 0.4 * len(kept))

    def test_cap_is_seeded_and_keeps_input_order(self) -> None:
        rows = self.rows()
        first, _ = cap_languages(rows, 0.4, seed=42)
        self.assertEqual(first, cap_languages(rows, 0.4, seed=42)[0])
        self.assertNotEqual(first, cap_languages(rows, 0.4, seed=7)[0])
        order = {id(r): i for i, r in enumerate(rows)}
        self.assertEqual([order[id(r)] for r in first], sorted(order[id(r)] for r in first))

    def test_exempt_rows_over_the_cap_stay(self) -> None:
        rows = [
            sft_row(r, answer_v2(r))
            for r in [merged(f"en{i}", None, None, "y") for i in range(5)] + [merged("de0", "de", "x")]
        ]
        kept, lost = cap_languages(rows, 0.5, seed=42)
        self.assertEqual(sum(r["native_lang"] == "en" for r in kept), 5)
        self.assertEqual(lost, {})

    def test_english_share_caps_english_only_answers_without_exemption(self) -> None:
        # 12 fr, frsmn, fren, 3 de, 3 en; en capped at 0.1 with no row exempt, the rest at 1.0.
        kept, lost = cap_languages(self.rows(), 1.0, seed=42, lang_shares={"en": 0.1})
        self.assertEqual(sum(r["native_lang"] == "en" for r in kept), 1)  # floor(0.1 * 18)
        self.assertEqual(lost, {"en": 2})
        # The English reading of a French name is a native answer and is never capped as English.
        self.assertIn("fren", [r["name"] for r in kept])

    def test_repeated_rows_are_kept_together(self) -> None:
        smn = sft_row(merged("Trewosz", "pl", "ˈtrɛvɔʂ", source="say-my-name"), answer_v2(
            merged("Trewosz", "pl", "ˈtrɛvɔʂ", source="say-my-name")))
        rows = [smn, smn] + self.rows()
        kept, _ = cap_languages(rows, 0.4, seed=42)
        self.assertEqual(sum(r is smn for r in kept), 2)


if __name__ == "__main__":
    unittest.main()
