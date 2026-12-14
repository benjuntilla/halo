"""Unit tests of {{IPAc-en}} expansion and subject extraction with invented leads and readings. Run from this directory:

  python3 -m unittest test_extract_wikipedia test_build_splits
"""

from __future__ import annotations

import unittest

from extract_wikipedia import (align_name, clean_name, expand_ipac_en, expand_respell, extract_subject,
                               parse_template, rows_for_article)


def ipac(wikitext: str) -> tuple[list[str], list[str]] | None:
    return expand_ipac_en(parse_template(wikitext, 0, len(wikitext)).positional)


class ExpandIPAcEnTest(unittest.TestCase):
    def test_phonemes_and_stress_concatenate(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|ˈ|f|ɒ|l|t|oʊ}}"), ([], ["ˈfɒltoʊ"]))

    def test_ascii_key_codes_map_to_ipa(self) -> None:
        # ' -> ˈ, % -> ˌ, @ -> ə, aI -> aɪ, tS -> tʃ, dZ -> dʒ, S -> ʃ
        self.assertEqual(ipac("{{IPAc-en|%|dZ|aI|'|S|@|tS}}"), ([], ["ˌdʒaɪˈʃətʃ"]))

    def test_underscore_is_a_word_space(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|n|i|ˈ|v|ɛ|k|_|ˈ|s|ɑː|ɹ|ə}}"), ([], ["niˈvɛk ˈsɑːrə"]))

    def test_leading_labels_are_returned_not_transcribed(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|US|lang|ˈ|v|ʌ|p}}"), (["us", "lang"], ["ˈvʌp"]))

    def test_label_codes_after_a_phoneme_are_invalid(self) -> None:
        self.assertIsNone(ipac("{{IPAc-en|ˈ|v|ʌ|p|US|v|ɪ|p}}"))

    def test_audio_and_other_named_parameters_are_ignored(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|audio=Demo.ogg|ˈ|ʃ|æ|v|ə}}"), ([], ["ˈʃævə"]))

    def test_alternatives_split_and_partial_ones_dropped(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|ɛ|n|ˈ|v|aɪ|t|ə|,_|iː|n|-}}"), ([], ["ɛnˈvaɪtə"]))
        self.assertEqual(ipac("{{IPAc-en|ˈ|z|uː|m|,_|ˈ|z|ʊ|m}}"), ([], ["ˈzuːm", "ˈzʊm"]))

    def test_elided_transcription_is_dropped(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|...|ˈ|t|ɔː|v|ə}}"), ([], []))

    def test_optional_sounds_keep_parentheses(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|ˈ|f|(|l|)|aɪ|v}}"), ([], ["ˈf(l)aɪv"]))

    def test_unknown_code_is_invalid(self) -> None:
        self.assertIsNone(ipac("{{IPAc-en|ˈ|m|æ|q}}"))

    def test_explicitly_numbered_parameters_fill_their_slots(self) -> None:
        self.assertEqual(ipac("{{IPAc-en|ˈ|3=p|v|4=ʌ}}"), ([], ["ˈvpʌ"]))
        self.assertEqual(ipac("{{IPAc-en|ˈ|v|4=p|ʌ}}"), ([], ["ˈvʌp"]))


class RespellTest(unittest.TestCase):
    def test_syllables_join_with_hyphens_and_underscore_is_space(self) -> None:
        self.assertEqual(expand_respell(["ZEH", "vith", "_", "OON", "ə", "RY", "nə"]), "ZEH-vith OON-ə-RY-nə")

    def test_hyphenated_syllable_gets_no_extra_hyphen(self) -> None:
        self.assertEqual(expand_respell(["FAL", "-vih"]), "FAL-vih")


class SubjectTest(unittest.TestCase):
    def test_english_and_respell_in_parenthetical(self) -> None:
        lead = "{{Infobox person|name='''Demo'''}}\n'''Telo Vairg''' ({{IPAc-en|v|ɛər|g}} {{respell|VAIRG}}; alias)"
        rows = rows_for_article("Telo Vairg", "Q1", "person", lead, {})
        self.assertEqual([(r["name"], r["english_ipa"], r["english_respell"]) for r in rows],
                         [("Vairg", "vɛərɡ", "VAIRG")])

    def test_native_reading_of_the_bold_name(self) -> None:
        lead = "'''Orpava Liven''' ({{IPA|ro|ˌorpa.va ˈli.ven|-|Ro-Orpava Liven.ogg}}; {{langx|de|Livenhof}}) here"
        rows = rows_for_article("Orpava Liven", "Q2", "place", lead, {})
        self.assertEqual([(r["name"], r["native_lang"], r["native_ipa"]) for r in rows],
                         [("Orpava Liven", "ro", "ˌorpa.va ˈli.ven")])

    def test_native_reading_of_the_language_template_name(self) -> None:
        lead = "'''Pevruna''' ({{langx|hy|[[wikt:Պեվրունա|Պեվրունա]]}}, {{IPA|hy|pɛvɾuˈnɑ}}) appears in the atlas"
        rows = rows_for_article("Pevruna", "Q3", "place", lead, {})
        self.assertEqual([(r["name"], r["native_lang"]) for r in rows], [("Պեվրունա", "hy")])

    def test_footnote_after_bold_and_both_readings_on_one_name(self) -> None:
        lead = "'''Sivra Nohl'''{{efn|{{IPAc-en|n|oʊ|l}}; {{IPA|de|noːl|lang}}}} maps rivers"
        rows = rows_for_article("Sivra Nohl", "Q4", "person", lead, {})
        self.assertEqual([(r["name"], r["english_ipa"], r["native_ipa"]) for r in rows], [("Nohl", "noʊl", "noːl")])

    def test_templates_after_a_second_bold_name_are_ignored(self) -> None:
        found = extract_subject("'''Nivra''' (also '''Velin Mavo''' {{IPAc-en|ˈ|m|ɑː|v|oʊ}})")
        self.assertIsNone(found["english"])

    def test_template_not_next_to_the_bold_is_ignored(self) -> None:
        found = extract_subject("'''Vuneko''' has a bridge. The label {{IPAc-en|v|uː|ˈ|n|ɛ|k|oʊ}} is separate")
        self.assertIsNone(found["english"])

    def test_language_mismatch_is_dropped(self) -> None:
        found = extract_subject("'''Vozmi''' ({{langx|sk|Vozmi}}, {{IPA|hu|ˈvozmi}}) has a station")
        self.assertIsNone(found["native"])
        self.assertEqual(found["native_drop"], "native_lang_mismatch")


class NameTest(unittest.TestCase):
    def test_partial_transcription_picks_the_matching_word(self) -> None:
        self.assertEqual(align_name("District of Pelvorn", "pɛlvɔːrn"), "Pelvorn")
        self.assertEqual(align_name("Nivek Maro Zenta II", "niˈvɛk ˈmɑːroʊ ˈzɛntə"), "Nivek Maro Zenta")

    def test_one_to_one_words_keep_the_whole_name(self) -> None:
        self.assertEqual(align_name("Frelon-sur-Tavique", "fʁəlɔ̃ syʁ tavik"), "Frelon-sur-Tavique")

    def test_unrelated_transcription_is_rejected(self) -> None:
        self.assertIsNone(align_name("Vessyne", "ˈnɔːltən"))

    def test_clean_name_strips_markup_and_nicknames(self) -> None:
        self.assertEqual(clean_name("[[Javo]] \"Vix\" Orvek"), "Javo Orvek")
        self.assertIsNone(clean_name("Foo, Bar"))


if __name__ == "__main__":
    unittest.main()
