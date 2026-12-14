"""Parse a model's pronunciation reply: the last JSON object carrying `ipa` (and `language`).

v1 answers are {"language", "ipa"}; v2 answers add "english": {"ipa", "respell"} or null. The nested English object
also carries an "ipa", so only top-level objects count: an object found inside another is never the answer.
"""

from __future__ import annotations

import json

_DECODER = json.JSONDecoder()


def _clean_ipa(value: object) -> str:
    return str(value).strip().strip("/[]")


def _top_level_objects(text: str) -> list[dict]:
    """Every JSON object in text that does not sit inside an earlier one, in order."""
    found, i = [], 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    return found


def parse_answer(text: str) -> dict[str, str | None]:
    """{"ipa", "language", "english_ipa", "english_respell"}; a missing field is None."""
    for obj in reversed(_top_level_objects(text or "")):
        if "ipa" not in obj:
            continue
        lang = obj.get("language")
        english = obj.get("english")
        english = english if isinstance(english, dict) else {}
        return {
            "ipa": _clean_ipa(obj["ipa"]),
            "language": str(lang).strip().lower() if lang else None,
            "english_ipa": _clean_ipa(english["ipa"]) if english.get("ipa") else None,
            "english_respell": str(english["respell"]).strip() if english.get("respell") else None,
        }
    return {"ipa": None, "language": None, "english_ipa": None, "english_respell": None}
