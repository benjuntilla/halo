"""General-capability guard: a base model vs its tuned adapter on the same public items, scored deterministically.

Four categories, each drawn with a fixed seed from a public HuggingFace dataset:
  math         openai/gsm8k (main, test): the last "Answer: <number>" (else the last number) must equal the gold.
  instruction  google/IFEval: prompt-level strict accuracy, on the prompts whose every instruction is one of the
               20 types checked below (ports of the reference checkers in google-research instruction_following_eval).
               The five types that need langdetect or nltk's punkt are left out, not approximated.
  knowledge    cais/mmlu (all, test): the answer letter at the start of the reply, or after "answer".
  tool_use     gorilla-llm/Berkeley-Function-Calling-Leaderboard BFCL_v3_simple: a JSON call
               {"name", "arguments"} checked against the function's schema and BFCL's possible answers.

Data loading needs huggingface_hub and pyarrow (present in the Modal image); scoring and statistics are stdlib-only,
so stored generations can be re-scored on any machine. The generation runs in configs/modal_halo.py::general_guard
(Gemma-4, poker) and ../ben-pronunciation/configs/modal_pron.py::general_guard (Ministral 3 8B, pronunciation).
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
import statistics
from typing import Any

DEFAULT_COUNTS = {"math": 250, "instruction": 150, "knowledge": 250, "tool_use": 100}
CATEGORIES = tuple(DEFAULT_COUNTS)
SAMPLE_SEED = 20261208

# ---------------------------------------------------------------------------------------------------------------
# Item building
# ---------------------------------------------------------------------------------------------------------------


# Dataset commits the items are drawn from, so the same seed always yields the same items.
DATASET_REVISIONS = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
}


def _hf_file(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset", revision=DATASET_REVISIONS[repo_id]
    )


def _parquet_rows(repo_id: str, filename: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(_hf_file(repo_id, filename)).to_pylist()


def _jsonl_rows(repo_id: str, filename: str) -> list[dict[str, Any]]:
    with open(_hf_file(repo_id, filename), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sample(rows: list[Any], n: int, salt: str) -> list[Any]:
    rng = random.Random(f"{SAMPLE_SEED}:{salt}")
    return rng.sample(rows, min(n, len(rows)))


GSM8K_TEMPLATE = (
    "Solve the following math problem. Reason step by step, then write the final answer on the last line "
    'as "Answer: <number>".\n\nProblem: {question}'
)
MMLU_TEMPLATE = (
    "The following is a multiple choice question about {subject}. Reply with only the letter (A, B, C or D) "
    "of the correct option.\n\n{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}"
)
BFCL_TEMPLATE = (
    "You can call the following function:\n{function}\n\nUser request: {question}\n\n"
    'Reply with only a JSON object of the form {{"name": <function name>, '
    '"arguments": {{<parameter>: <value>, ...}}}} '
    "that calls the function to fulfil the request. Write no other text."
)


def build_math_items(n: int) -> list[dict[str, Any]]:
    rows = _parquet_rows("openai/gsm8k", "main/test-00000-of-00001.parquet")
    indexed = list(enumerate(rows))
    items = []
    for idx, row in _sample(indexed, n, "gsm8k"):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append(
            {
                "id": f"gsm8k-test-{idx}",
                "category": "math",
                "prompt": GSM8K_TEMPLATE.format(question=row["question"]),
                "gold": gold,
            }
        )
    return items


def build_knowledge_items(n: int) -> list[dict[str, Any]]:
    rows = _parquet_rows("cais/mmlu", "all/test-00000-of-00001.parquet")
    indexed = list(enumerate(rows))
    items = []
    for idx, row in _sample(indexed, n, "mmlu"):
        a, b, c, d = row["choices"]
        items.append(
            {
                "id": f"mmlu-test-{idx}",
                "category": "knowledge",
                "prompt": MMLU_TEMPLATE.format(
                    subject=row["subject"].replace("_", " "), question=row["question"], a=a, b=b, c=c, d=d
                ),
                "gold": "ABCD"[row["answer"]],
            }
        )
    return items


def build_instruction_items(n: int) -> list[dict[str, Any]]:
    rows = _jsonl_rows("google/IFEval", "ifeval_input_data.jsonl")
    eligible = [r for r in rows if all(i in IFEVAL_CHECKERS for i in r["instruction_id_list"])]
    eligible.sort(key=lambda r: r["key"])
    return [
        {
            "id": f"ifeval-{r['key']}",
            "category": "instruction",
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
        }
        for r in _sample(eligible, n, "ifeval")
    ]


_BFCL_TYPE_FOR_PROMPT = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def _bfcl_schema_for_prompt(node: Any) -> Any:
    """BFCL's own conversion of its Python-flavoured types to JSON-schema names for non-Python models."""
    if isinstance(node, dict):
        out = {k: _bfcl_schema_for_prompt(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            out["type"] = _BFCL_TYPE_FOR_PROMPT.get(out["type"], out["type"])
        return out
    if isinstance(node, list):
        return [_bfcl_schema_for_prompt(v) for v in node]
    return node


def build_tool_use_items(n: int) -> list[dict[str, Any]]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    questions = _jsonl_rows(repo, "BFCL_v3_simple.json")
    answers = {r["id"]: r["ground_truth"] for r in _jsonl_rows(repo, "possible_answer/BFCL_v3_simple.json")}
    items = []
    for row in _sample(questions, n, "bfcl-simple"):
        (function,) = row["function"]
        (turn,) = row["question"]
        (ground_truth,) = answers[row["id"]]
        items.append(
            {
                "id": f"bfcl-{row['id']}",
                "category": "tool_use",
                "prompt": BFCL_TEMPLATE.format(
                    function=json.dumps(_bfcl_schema_for_prompt(function), ensure_ascii=False),
                    question=turn[-1]["content"],
                ),
                "function": function,
                "ground_truth": ground_truth,
            }
        )
    return items


def build_items(counts: dict[str, int] | None = None) -> list[dict[str, Any]]:
    counts = {**DEFAULT_COUNTS, **(counts or {})}
    builders = {
        "math": build_math_items,
        "instruction": build_instruction_items,
        "knowledge": build_knowledge_items,
        "tool_use": build_tool_use_items,
    }
    return [item for cat in CATEGORIES for item in builders[cat](counts[cat])]


# ---------------------------------------------------------------------------------------------------------------
# Math (GSM8K)
# ---------------------------------------------------------------------------------------------------------------

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def extract_math_answer(text: str) -> str | None:
    tagged = re.findall(r"answer\W{0,6}?\$?\s*(" + _NUMBER + ")", text, flags=re.IGNORECASE)
    boxed = re.findall(r"\\boxed\{\s*\\?\$?(" + _NUMBER + ")", text)
    found = tagged or boxed or re.findall(_NUMBER, text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def _same_number(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return False


def score_math(item: dict[str, Any], text: str) -> dict[str, Any]:
    pred = extract_math_answer(text)
    return {"correct": pred is not None and _same_number(pred, item["gold"]), "pred": pred}


# ---------------------------------------------------------------------------------------------------------------
# Knowledge (MMLU)
# ---------------------------------------------------------------------------------------------------------------


def extract_choice_letter(text: str) -> str | None:
    lead = re.match(r"^\W*\(?([ABCD])\b", text.strip())
    if lead:
        return lead.group(1)
    after = re.search(r"answer(?:\s+is)?\W{0,20}?\(?([ABCD])\b", text, flags=re.IGNORECASE)
    if after:
        return after.group(1)
    # A worked solution that ends with the letter alone on its last line.
    last_line = re.search(r"\n\W*([ABCD])\W*$", text.strip())
    return last_line.group(1) if last_line else None


def score_knowledge(item: dict[str, Any], text: str) -> dict[str, Any]:
    pred = extract_choice_letter(text)
    return {"correct": pred == item["gold"], "pred": pred}


# ---------------------------------------------------------------------------------------------------------------
# Instruction following (IFEval, strict). Each checker mirrors the reference instructions.py check_following.
# ---------------------------------------------------------------------------------------------------------------


def _relation_holds(actual: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return actual < target
    if relation == "at least":
        return actual >= target
    raise ValueError(f"unknown IFEval relation {relation!r}")


def _if_keywords_existence(r: str, keywords: list[str]) -> bool:
    return all(re.search(k, r, flags=re.IGNORECASE) for k in keywords)


def _if_keywords_frequency(r: str, keyword: str, frequency: int, relation: str) -> bool:
    return _relation_holds(len(re.findall(keyword, r, flags=re.IGNORECASE)), relation, frequency)


def _if_forbidden_words(r: str, forbidden_words: list[str]) -> bool:
    return not any(re.search(r"\b" + w + r"\b", r, flags=re.IGNORECASE) for w in forbidden_words)


def _if_letter_frequency(r: str, letter: str, let_frequency: int, let_relation: str) -> bool:
    return _relation_holds(collections.Counter(r.lower())[letter.lower()], let_relation, let_frequency)


def _if_number_paragraphs(r: str, num_paragraphs: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", r)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def _if_number_words(r: str, num_words: int, relation: str) -> bool:
    # The reference counts nltk RegexpTokenizer(r"\w+") tokens, which is this regex.
    return _relation_holds(len(re.findall(r"\w+", r)), relation, num_words)


def _if_nth_paragraph_first_word(r: str, num_paragraphs: int, nth_paragraph: int, first_word: str) -> bool:
    paragraphs = re.split(r"\n\n", r)
    count = len(paragraphs) - sum(1 for p in paragraphs if not p.strip())
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for ch in word:
        if ch in {".", ",", "?", "!", "'", '"'}:
            break
        found += ch.lower()
    return count == num_paragraphs and found == first_word.lower()


def _if_number_placeholders(r: str, num_placeholders: int) -> bool:
    return len(re.findall(r"\[.*?\]", r)) >= num_placeholders


def _if_postscript(r: str, postscript_marker: str) -> bool:
    if postscript_marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif postscript_marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + postscript_marker.lower() + r".*$"
    return bool(re.findall(pattern, r.lower(), flags=re.MULTILINE))


def _if_number_bullet_lists(r: str, num_bullets: int) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", r, flags=re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def _if_constrained_response(r: str) -> bool:
    return any(o in r.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def _if_number_highlighted_sections(r: str, num_highlights: int) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= num_highlights


def _if_multiple_sections(r: str, section_spliter: str, num_sections: int) -> bool:
    sections = re.split(r"\s?" + section_spliter + r"\s?\d+\s?", r)
    return len(sections) - 1 >= num_sections


def _if_json_format(r: str) -> bool:
    value = (
        r.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _if_title(r: str) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))


def _if_two_responses(r: str) -> bool:
    parts = r.split("******")
    valid = []
    for index, part in enumerate(parts):
        if not part.strip():
            if index not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _if_repeat_prompt(r: str, prompt_to_repeat: str) -> bool:
    return r.strip().lower().startswith(prompt_to_repeat.strip().lower())


def _if_end_checker(r: str, end_phrase: str) -> bool:
    return r.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def _if_quotation(r: str) -> bool:
    value = r.strip()
    return len(value) > 1 and value[0] == '"' and value[-1] == '"'


def _if_no_comma(r: str) -> bool:
    return not re.search(r"\,", r)


IFEVAL_CHECKERS = {
    "keywords:existence": _if_keywords_existence,
    "keywords:frequency": _if_keywords_frequency,
    "keywords:forbidden_words": _if_forbidden_words,
    "keywords:letter_frequency": _if_letter_frequency,
    "length_constraints:number_paragraphs": _if_number_paragraphs,
    "length_constraints:number_words": _if_number_words,
    "length_constraints:nth_paragraph_first_word": _if_nth_paragraph_first_word,
    "detectable_content:number_placeholders": _if_number_placeholders,
    "detectable_content:postscript": _if_postscript,
    "detectable_format:number_bullet_lists": _if_number_bullet_lists,
    "detectable_format:constrained_response": _if_constrained_response,
    "detectable_format:number_highlighted_sections": _if_number_highlighted_sections,
    "detectable_format:multiple_sections": _if_multiple_sections,
    "detectable_format:json_format": _if_json_format,
    "detectable_format:title": _if_title,
    "combination:two_responses": _if_two_responses,
    "combination:repeat_prompt": _if_repeat_prompt,
    "startend:end_checker": _if_end_checker,
    "startend:quotation": _if_quotation,
    "punctuation:no_comma": _if_no_comma,
}


def score_instruction(item: dict[str, Any], text: str) -> dict[str, Any]:
    followed = []
    for instruction_id, kwargs in zip(item["instruction_id_list"], item["kwargs"], strict=True):
        args = {k: v for k, v in (kwargs or {}).items() if v is not None}
        # Like the reference, an empty response follows nothing.
        followed.append(bool(text.strip()) and IFEVAL_CHECKERS[instruction_id](text, **args))
    return {"correct": all(followed), "followed": followed}


# ---------------------------------------------------------------------------------------------------------------
# Tool use (BFCL simple): JSON parse, schema check, BFCL possible-answer match
# ---------------------------------------------------------------------------------------------------------------


def parse_json_call(text: str) -> dict[str, Any] | None:
    body = text.strip()
    fenced = re.fullmatch(r"```(?:json|JSON)?\s*(.*?)\s*```", body, flags=re.DOTALL)
    if fenced:
        body = fenced.group(1)
    try:
        call = json.loads(body)
    except ValueError:
        return None
    return call if isinstance(call, dict) else None


def _bfcl_type_ok(value: Any, bfcl_type: str) -> bool:
    if bfcl_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if bfcl_type == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if bfcl_type == "string":
        return isinstance(value, str)
    if bfcl_type == "boolean":
        return isinstance(value, bool)
    if bfcl_type in ("array", "tuple"):
        return isinstance(value, list)
    if bfcl_type == "dict":
        return isinstance(value, dict)
    return True  # "any"


def schema_errors(call: dict[str, Any], function: dict[str, Any], expected_name: str) -> list[str]:
    """expected_name is BFCL's possible-answer key, which in a few rows differs from the declared function name."""
    names = {n for name in (function["name"], expected_name) for n in (name, name.replace(".", "_"))}
    errors = []
    if call.get("name") not in names:
        errors.append(f"name {call.get('name')!r} != {function['name']!r}")
    args = call.get("arguments")
    if not isinstance(args, dict):
        return [*errors, "arguments is not an object"]
    params = function["parameters"].get("properties", {})
    for name in function["parameters"].get("required", []):
        if name not in args:
            errors.append(f"missing required {name!r}")
    for name, value in args.items():
        if name not in params:
            errors.append(f"unknown parameter {name!r}")
        elif not _bfcl_type_ok(value, params[name].get("type", "any")):
            errors.append(f"{name!r} is not {params[name].get('type')}")
    return errors


def _bfcl_normalize(value: Any) -> Any:
    """BFCL's string standardization (lowercase, no spaces or ,./-_*^), applied through lists and dicts."""
    if isinstance(value, str):
        return re.sub(r"[ ,./\-_*^]", "", value).lower()
    if isinstance(value, list):
        return [_bfcl_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _bfcl_normalize(v) for k, v in value.items()}
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _bfcl_dict_matches(value: Any, expected: dict[str, list[Any]]) -> bool:
    """A dict-valued possible answer lists the possible values of each key, with "" marking an optional key."""
    if not isinstance(value, dict) or not set(value) <= set(expected):
        return False
    return all(
        _bfcl_value_matches(value[k], options) if k in value else "" in options for k, options in expected.items()
    )


def _bfcl_value_matches(value: Any, possible: list[Any]) -> bool:
    target = _bfcl_normalize(value)
    for option in possible:
        if isinstance(option, dict):
            if _bfcl_dict_matches(value, option):
                return True
        elif option != "" and target == _bfcl_normalize(option):
            return True
    return False


def score_tool_use(item: dict[str, Any], text: str) -> dict[str, Any]:
    call = parse_json_call(text)
    if call is None:
        return {"correct": False, "valid_json": False, "schema_ok": False, "errors": ["not a JSON object"]}
    ((expected_name, expected),) = item["ground_truth"].items()
    errors = schema_errors(call, item["function"], expected_name)
    schema_ok = not errors
    args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    for name, possible in expected.items():
        if name not in args:
            if "" not in possible:
                errors.append(f"missing {name!r}")
        elif not _bfcl_value_matches(args[name], possible):
            errors.append(f"{name!r}={args[name]!r} not in {possible!r}")
    return {"correct": not errors, "valid_json": True, "schema_ok": schema_ok, "errors": errors}


SCORERS = {
    "math": score_math,
    "instruction": score_instruction,
    "knowledge": score_knowledge,
    "tool_use": score_tool_use,
}


def score_item(item: dict[str, Any], text: str) -> dict[str, Any]:
    return SCORERS[item["category"]](item, text)


# ---------------------------------------------------------------------------------------------------------------
# Paired statistics and report
# ---------------------------------------------------------------------------------------------------------------

BOOTSTRAP_RESAMPLES = 10_000


def paired_bootstrap_ci(a: list[float], b: list[float], seed: str) -> tuple[float, float, float]:
    """Mean of b - a with a 95% percentile CI from resampling the paired items."""
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    rng = random.Random(f"{SAMPLE_SEED}:bootstrap:{seed}")
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_RESAMPLES))
    return sum(diffs) / n, means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def mcnemar_exact_p(base_only: int, tuned_only: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs."""
    n = base_only + tuned_only
    if n == 0:
        return 1.0
    k = min(base_only, tuned_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """records: one per item with `base` and `tuned` dicts holding `text`, `completion_tokens` and `finish_reason`."""
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        groups[rec["category"]].append(rec)
        groups["overall"].append(rec)
    summary = {}
    for cat in [*CATEGORIES, "overall"]:
        recs = groups.get(cat, [])
        if not recs:
            continue
        base = [float(r["base"]["score"]["correct"]) for r in recs]
        tuned = [float(r["tuned"]["score"]["correct"]) for r in recs]
        diff, lo, hi = paired_bootstrap_ci(base, tuned, cat)
        base_only = sum(1 for x, y in zip(base, tuned, strict=True) if x > y)
        tuned_only = sum(1 for x, y in zip(base, tuned, strict=True) if y > x)
        base_len = [float(r["base"]["completion_tokens"]) for r in recs]
        tuned_len = [float(r["tuned"]["completion_tokens"]) for r in recs]
        len_diff, len_lo, len_hi = paired_bootstrap_ci(base_len, tuned_len, f"{cat}:length")
        row = {
            "n": len(recs),
            "base_acc": statistics.fmean(base),
            "tuned_acc": statistics.fmean(tuned),
            "diff": diff,
            "diff_ci95": [lo, hi],
            "base_only_correct": base_only,
            "tuned_only_correct": tuned_only,
            "mcnemar_p": mcnemar_exact_p(base_only, tuned_only),
            "base_mean_tokens": statistics.fmean(base_len),
            "tuned_mean_tokens": statistics.fmean(tuned_len),
            "tokens_diff": len_diff,
            "tokens_diff_ci95": [len_lo, len_hi],
            "base_truncated": sum(r["base"]["finish_reason"] == "length" for r in recs),
            "tuned_truncated": sum(r["tuned"]["finish_reason"] == "length" for r in recs),
        }
        if cat == "tool_use":
            for side in ("base", "tuned"):
                row[f"{side}_valid_json"] = statistics.fmean(float(r[side]["score"]["valid_json"]) for r in recs)
                row[f"{side}_schema_ok"] = statistics.fmean(float(r[side]["score"]["schema_ok"]) for r in recs)
        if cat == "instruction":
            for side in ("base", "tuned"):
                flags = [f for r in recs for f in r[side]["score"]["followed"]]
                row[f"{side}_instruction_level"] = statistics.fmean(float(f) for f in flags)
        summary[cat] = row
    return summary


def score_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for rec in records:
        for side in ("base", "tuned"):
            rec[side]["score"] = score_item(rec, rec[side]["text"])
    return records


def render_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Category | n | Base acc | Tuned acc | Diff (tuned − base) [95% CI] | Base-only / tuned-only correct "
        "| McNemar p | Mean tokens base → tuned (diff [95% CI]) | Truncated base / tuned |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cat, r in summary.items():
        lines.append(
            f"| {cat} | {r['n']} | {r['base_acc']:.3f} | {r['tuned_acc']:.3f} "
            f"| {r['diff']:+.3f} [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] "
            f"| {r['base_only_correct']} / {r['tuned_only_correct']} | {r['mcnemar_p']:.3f} "
            f"| {r['base_mean_tokens']:.1f} → {r['tuned_mean_tokens']:.1f} "
            f"({r['tokens_diff']:+.1f} [{r['tokens_diff_ci95'][0]:+.1f}, {r['tokens_diff_ci95'][1]:+.1f}]) "
            f"| {r['base_truncated']} / {r['tuned_truncated']} |"
        )
    return "\n".join(lines)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Re-score stored general-guard generations and print the table.")
    p.add_argument("records", help="JSONL written by configs/modal_halo.py::general_guard")
    args = p.parse_args()
    with open(args.records, encoding="utf-8") as f:
        records = score_records([json.loads(line) for line in f if line.strip()])
    summary = summarize(records)
    print(render_table(summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
