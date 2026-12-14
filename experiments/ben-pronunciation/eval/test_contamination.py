"""Unit tests for eval/contamination.py and data/make_sft.py's held-out filter.

Run from the repo root:
  python3 -m unittest discover -s experiments/ben-pronunciation/eval -p 'test_contamination.py' -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contamination as c  # noqa: E402

MAKE_SFT = Path(__file__).resolve().parents[1] / "data" / "make_sft.py"


class FoldAndTokensTest(unittest.TestCase):
    def test_fold_strips_diacritics_and_whole_letters(self) -> None:
        self.assertEqual(c.fold("  Łukasz  Żółć "), "lukasz zolc")
        self.assertEqual(c.fold("Søren"), "soren")

    def test_tokens_split_on_whitespace_hyphen_and_apostrophe(self) -> None:
        self.assertEqual(c.name_tokens("Anne-Marie d'Arc O’Neil"), {"anne", "marie", "d", "arc", "o", "neil"})


class WithinOneEditTest(unittest.TestCase):
    def test_substitution_insertion_deletion(self) -> None:
        self.assertTrue(c.within_one_edit("kowalski", "kowalska"))
        self.assertTrue(c.within_one_edit("dawid", "dawidd"))
        self.assertTrue(c.within_one_edit("anna", "ana"))
        self.assertTrue(c.within_one_edit("anna", "anna"))

    def test_two_edits_and_transpositions_are_not_near(self) -> None:
        self.assertFalse(c.within_one_edit("maria", "marta2"))
        self.assertFalse(c.within_one_edit("abcd", "bacd"))
        self.assertFalse(c.within_one_edit("anna", "an"))


class HeldOutNamesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.held_out = c.HeldOutNames(["Zoë", "Anne-Marie", "Kowalski", "Li"])

    def test_exact_folded_spelling(self) -> None:
        self.assertEqual(self.held_out.exact("ZOE"), "Zoë")
        self.assertEqual(self.held_out.match("zoe"), "exact")

    def test_shared_token(self) -> None:
        self.assertEqual(self.held_out.shared_token("Marie Curie"), ("marie", "Anne-Marie"))
        self.assertEqual(self.held_out.match("Marie Curie"), "token")

    def test_near_duplicate_spelling(self) -> None:
        self.assertEqual(self.held_out.near("Kowalska"), "Kowalski")
        self.assertEqual(self.held_out.near("Kowalsky"), "Kowalski")
        self.assertEqual(self.held_out.match("Kowalskí"), "exact")
        self.assertEqual(self.held_out.match("Kowalsk"), "near")

    def test_names_under_four_characters_skip_the_near_rule(self) -> None:
        self.assertIsNone(self.held_out.near("Lu"))
        self.assertIsNone(self.held_out.match("Lia"))
        self.assertIsNone(c.HeldOutNames(["Anna"]).near("Ann"))

    def test_unrelated_name_passes(self) -> None:
        self.assertIsNone(self.held_out.match("Bartosz"))


class TokenRuleStopTokensTest(unittest.TestCase):
    def test_short_tokens_and_stop_tokens_do_not_chain_place_names(self) -> None:
        held_out = c.HeldOutNames(["Saint-Denis-de-la-Réunion", "Stratford-upon-Avon", "San José del Monte"])
        for train_name in ("Saint-Malo", "Newcastle upon Tyne", "San Diego", "Rio de la Plata", "Sainte-Croix"):
            self.assertIsNone(held_out.shared_token(train_name), train_name)

    def test_long_name_tokens_still_match(self) -> None:
        held_out = c.HeldOutNames(["Saint-Denis-de-la-Réunion", "San José del Monte"])
        self.assertEqual(held_out.shared_token("Denis Diderot"), ("denis", "Saint-Denis-de-la-Réunion"))
        self.assertEqual(held_out.match("Monte Carlo"), "token")
        self.assertEqual(held_out.shared_token("José Martí"), ("jose", "San José del Monte"))

    def test_match_tokens_drop_short_and_stop_tokens(self) -> None:
        self.assertEqual(c.match_tokens("Notre-Dame-de-Bondeville"), {"bondeville"})
        self.assertEqual(c.match_tokens("Abd al-Aziz"), {"aziz"})
        self.assertTrue(all(len(t) >= c.TOKEN_MIN_CHARS and t == c.fold(t) for t in c.STOP_TOKENS))

    def test_token_name_counts_counts_distinct_names(self) -> None:
        counts = c.token_name_counts(["Saint-Malo", "Saint-Malo", "Saint-Lô", "Malo"])
        self.assertEqual(counts, {"saint": 2, "malo": 2})


class OverlapReportTest(unittest.TestCase):
    def test_counts_both_sides_per_rule(self) -> None:
        report = c.overlap(["Zoe", "Zoe", "Marie Curie", "Kowalska", "Bartosz"], ["Zoë", "Anne-Marie", "Kowalski"])
        self.assertEqual(report["exact"]["train_rows"], 2)
        self.assertEqual(report["exact"]["held_out_names"], 1)
        # "zoe" is under TOKEN_MIN_CHARS, so only "marie" is a shared token.
        self.assertEqual(report["token"]["train_rows"], 1)
        self.assertEqual(report["token"]["held_out_names"], 1)
        self.assertEqual(report["near"]["train_rows"], 1)
        self.assertEqual(report["near"]["examples"], ["Kowalska ~ Kowalski"])
        self.assertEqual(report["any"], {"train_rows": 4, "held_out_names": 3})


class NameMentionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mentions = c.NameMentions(["María", "Anne-Marie", "Łukasz Nowak", "Li"])

    def test_finds_name_words_in_sequence_diacritics_folded(self) -> None:
        self.assertEqual(self.mentions.find_all("Ask Maria's sister."), {"María"})
        self.assertEqual(self.mentions.find_all("Anne Marie and Lukasz Nowak met."), {"Anne-Marie", "Łukasz Nowak"})

    def test_case_partial_words_and_short_names_do_not_match(self) -> None:
        self.assertEqual(self.mentions.find_all("maria, Mariana, Nowak Łukasz, Li Wei"), set())

    def test_rows_without_a_name_are_text_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            path.write_text(
                json.dumps({"name": "Zoe", "messages": []})
                + "\n"
                + json.dumps({"messages": [{"role": "user", "content": "Hi María"}]})
                + "\n",
                encoding="utf-8",
            )
            names, texts = c.read_training_rows(path)
        self.assertEqual((names, texts), (["Zoe"], ["Hi María"]))
        report = c.mention_overlap(texts, ["Maria", "Kowalski"])
        self.assertEqual((report["train_rows"], report["held_out_names"]), (1, 1))


class MakeSftFilterTest(unittest.TestCase):
    def test_held_out_names_never_reach_training_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train = tmp_path / "train.tsv"
            train.write_text(
                "name\tlang\tkind\tipa\n"
                "Zoe\tfr\tgiven\tzoe\n"
                "Marie Curie\tfr\tboth\tmaʁi kyʁi\n"
                "Kowalska\tpl\tsurname\tkɔvalska\n"
                "Lia\tit\tgiven\tlia\n"
                "Bartosz\tpl\tgiven\tbartɔʂ\n",
                encoding="utf-8",
            )
            check = tmp_path / "check_set.jsonl"
            check.write_text(json.dumps({"name": "Zoë"}) + "\n" + json.dumps({"name": "Li"}) + "\n", encoding="utf-8")
            test = tmp_path / "test.tsv"
            test.write_text(
                "name\tlang\tkind\tipa\nAnne-Marie\tfr\tgiven\tanmaʁi\nKowalski\tpl\tsurname\tx\n", encoding="utf-8"
            )
            out = tmp_path / "out.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    str(MAKE_SFT),
                    "--input",
                    str(train),
                    "--exclude",
                    str(check),
                    str(test),
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            names = [json.loads(line)["name"] for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(names, ["Lia", "Bartosz"])


if __name__ == "__main__":
    unittest.main()
