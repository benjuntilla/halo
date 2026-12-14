"""Unit tests of the IPA -> Wikipedia respelling (Help:Pronunciation respelling key)."""

from __future__ import annotations

import unittest

from respell import first_alternative, respell, validate


class RespellKeyTest(unittest.TestCase):
    """Invented sound sequences exercising the respelling key."""

    def test_key_examples(self) -> None:
        self.assertEqual(respell("fləˌzʌnviˈeɪʃən"), "flə-ZUN-vee-AY-shən")
        self.assertEqual(respell("ˈzaɪp"), "ZYPE")
        self.assertEqual(respell("ˈaɪs.fə"), "EYESS-fə")
        self.assertEqual(respell("ˈvɪŋtər"), "VING-tər")
        self.assertEqual(respell("ˈzrɪŋk"), "ZRINK")
        self.assertEqual(respell("ˈzɛljuː"), "ZEL-yoo")

    def test_checked_vowel_exceptions_before_a_stressed_vowel(self) -> None:
        self.assertEqual(respell("zæˈteɪ"), "za-TAY")  # aspirated /t/ stays in the stressed syllable
        self.assertEqual(respell("vʌˈstriːvə"), "vuh-STREE-və")  # /s/ + consonant onset kept; open ʌ is 'uh'
        self.assertEqual(respell("ʒæˈloʊ"), "zhal-OH")


class RespellWikipediaTest(unittest.TestCase):
    """Synthetic cases for the Wikipedia convention, not article transcriptions."""

    def test_syllables_stress_and_spellings(self) -> None:
        cases = {
            "dæˈzuːvə": "daz-OO-və",
            "məˈzɛfə": "mə-ZEF-ə",
            "ˈzærəvɪs": "ZARR-ə-viss",
            "ˈfaɪzvən": "FYZE-vən",
            "ˈvoʊməˌraɪ əˈzuːn": "VOH-mə-RY ə-ZOON",
            "vəˈɡɪəruː": "və-GHEER-oo",
            "zɑːrˈfɛəroʊ": "zar-FAIR-oh",
            "ˈfʌspənɪtʃ": "FUSS-pə-nitch",
            "rɪnˈzɪθɡoʊ": "rin-ZITH-goh",
            "vɑːx": "VAHKH",
            "ˈvlæŋk.zɜːrp": "VLANK-zurp",
            "zɒ̃ˈpɑː": "zon-PAH",
            "ˈɛvərɒsk": "EV-ə-rosk",
        }
        for ipa, expected in cases.items():
            with self.subTest(ipa=ipa):
                self.assertEqual(respell(ipa), expected)

    def test_no_stress_mark(self) -> None:
        self.assertEqual(respell("ɡruːvɡ"), "GROOVG")  # one word: its first syllable is stressed
        self.assertEqual(respell("vɪŋk dɔːrf"), "vink dorf")  # several words: none is

    def test_optional_sounds_keep_parentheses(self) -> None:
        self.assertEqual(respell("ləˈ(h)uːə"), "lə-(H)OO-ə")

    def test_secondary_stress_caps_switch(self) -> None:
        self.assertEqual(respell("ˌzɒlfɪˈðɛmæn", secondary_caps=False), "zol-fidh-EM-an")
        self.assertEqual(respell("ˌzɒlfɪˈðɛmæn"), "ZOL-fidh-EM-an")


class ValidateTest(unittest.TestCase):
    def test_first_alternative_and_metrics(self) -> None:
        self.assertEqual(first_alternative("foh-ZEM-ə, FOH-ə-"), "foh-ZEM-ə")
        rows = [{"english_ipa": "dæˈzuːvə", "english_respell": "daz-OO-və"},
                {"english_ipa": "ˈvrɛnd", "english_respell": "VREND, vrend"},
                {"english_ipa": "ˈzaɪp", "english_respell": "ZIPE"}]
        report = validate(rows)
        self.assertEqual(report["rows"], 3)
        self.assertAlmostEqual(report["exact"], 2 / 3)
        self.assertAlmostEqual(report["cer_mean"], (0 + 0 + 1 / 4) / 3)


if __name__ == "__main__":
    unittest.main()
