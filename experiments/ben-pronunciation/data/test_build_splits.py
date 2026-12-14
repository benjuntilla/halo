"""Unit tests of the spelling-grouped split: no spelling, folded twin or shared whole-name word crosses splits."""

from __future__ import annotations

import unittest

from build_splits import assign_splits, bucket, clean_rows, fold, leaks, spelling_groups


def row(name: str, lang: str = "de", source: str = "wikipedia") -> dict:
    return {"name": name, "wiki_title": None, "qid": None, "kind": "person", "english_ipa": None,
            "english_respell": None, "native_lang": lang, "native_ipa": "x", "source": source}


class FoldTest(unittest.TestCase):
    def test_case_diacritics_and_punctuation_fold(self) -> None:
        self.assertEqual(fold("José"), fold("jose"))
        self.assertEqual(fold("Jean-Paul"), fold("JEAN PAUL"))
        self.assertEqual(fold("Łódź"), "lodz")
        self.assertNotEqual(fold("Anna"), fold("Hanna"))


class GroupTest(unittest.TestCase):
    def test_twins_and_whole_name_words_share_a_group(self) -> None:
        groups = spelling_groups(["Müller", "muller", "Thomas Müller", "Thomas", "Anna Schmidt"])
        self.assertEqual(groups[fold("Müller")], groups[fold("Thomas Müller")])
        self.assertEqual(groups[fold("Thomas")], groups[fold("Thomas Müller")])
        # 'Anna' and 'Schmidt' are not whole names here, so the name stays on its own.
        self.assertNotEqual(groups[fold("Anna Schmidt")], groups[fold("Thomas")])

    def test_group_key_does_not_depend_on_order(self) -> None:
        names = ["Thomas Müller", "Müller", "Thomas", "Mueller"]
        self.assertEqual(spelling_groups(names), spelling_groups(list(reversed(names))))


class SplitTest(unittest.TestCase):
    def build(self, names: list[str], pinned: set[str] = frozenset(), cap: float = 1.0) -> dict[str, list[dict]]:
        rows, _ = clean_rows([row(n) for n in names])
        split_of, self.notes = assign_splits(rows, set(pinned), cap)
        out: dict[str, list[dict]] = {"train": [], "dev": [], "test": [], "fresh_pool": []}
        for r in rows:
            out[split_of[fold(r["name"])]].append(r)
        return out

    def test_no_leakage_across_splits(self) -> None:
        names = [f"Name{i}" for i in range(400)] + [f"Name{i} Name{i + 1}" for i in range(0, 400, 7)]
        names += ["José", "jose", "JOSÉ", "José Name3"]
        splits = self.build(names)
        self.assertEqual(leaks(splits), [])
        self.assertTrue(all(splits[s] for s in splits), "every split gets rows at this size")
        where = {fold(r["name"]): s for s, rows in splits.items() for r in rows}
        self.assertEqual(where[fold("José")], where[fold("Name3")])

    def test_leak_detector_flags_a_crossing(self) -> None:
        crossing = {"train": [row("Thomas")], "dev": [row("Thomas Müller")], "test": [], "fresh_pool": []}
        self.assertEqual(leaks(crossing), ["thomas"])

    def test_pinned_names_go_to_test(self) -> None:
        names = [f"Name{i}" for i in range(50)]
        splits = self.build(names, pinned={fold("Name7")})
        self.assertIn("Name7", [r["name"] for r in splits["test"]])

    def test_oversized_group_goes_to_train(self) -> None:
        names = ["Hub"] + [f"Hub X{i}" for i in range(30)] + [f"Other{i}" for i in range(30)]
        splits = self.build(names, cap=0.1)
        self.assertIn("Hub", [r["name"] for r in splits["train"]])

    def test_pinned_name_in_oversized_group_goes_to_test_not_train(self) -> None:
        names = ["Hub"] + [f"Hub X{i}" for i in range(30)] + [f"Other{i}" for i in range(30)] + ["Hub X3"]
        splits = self.build(names, pinned={fold("Hub X3"), fold("Hub")}, cap=0.1)
        train = {fold(r["name"]) for r in splits["train"]}
        test = {fold(r["name"]) for r in splits["test"]}
        self.assertEqual(test & {fold("Hub"), fold("Hub X3")}, {fold("Hub"), fold("Hub X3")})
        self.assertNotIn(fold("Hub"), train)
        self.assertNotIn(fold("Hub X3"), train)
        # The rest of the oversized group stays in train; only the pinned spellings are split out, and the leak
        # check skips them.
        self.assertIn(fold("Hub X4"), train)
        self.assertEqual(self.notes["pinned_in_oversized"], sorted([fold("Hub"), fold("Hub X3")]))
        self.assertEqual(self.notes["pinned_in_oversized_rows"], 2)
        self.assertNotEqual(leaks(splits), [])
        self.assertEqual(leaks(splits, frozenset(self.notes["pinned_in_oversized"])), [])

    def test_bucket_is_deterministic(self) -> None:
        self.assertEqual(bucket("anna"), bucket("anna"))
        counts = {s: 0 for s in ("train", "dev", "test", "fresh_pool")}
        for i in range(10000):
            counts[bucket(f"k{i}")] += 1
        self.assertTrue(900 < counts["fresh_pool"] < 1100 and 400 < counts["test"] < 600)


if __name__ == "__main__":
    unittest.main()
