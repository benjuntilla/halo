"""Assemble the HuggingFace model card and dataset card (plus file lists) for the name-pronunciation LoRA, v2.3.

Dry run (default): writes <out-dir>/model/ and <out-dir>/dataset/, each with README.md and manifest.json (every file
the upload would push, with size and sha256). Nothing is sent anywhere.
Upload (only when the team says so): one commit per repo; a repo it creates is private unless --public is given.
The adapter lives on the Modal Volume; fetch it first:

  modal volume get halo-pron /checkpoints/ministral3-8b-pron-v23/checkpoint-1704 /home/ben/halo-logs/pron/v23/adapter
  python3 experiments/ben-pronunciation/scripts/prepare_hf_bundle.py
  uv run --with huggingface_hub python3 experiments/ben-pronunciation/scripts/prepare_hf_bundle.py --upload

Numbers come from eval/results/heldout_base.json, eval/results/heldout_v23-ck1704.json,
eval/results/general_guard_shared-base_v1.1a-v2.3.json and the check-set table below (README.md, "v2.3 results" and
"Training v2 (Wikipedia and English readings)").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR.parent / "report-tools"))
sys.path.insert(0, str(EXP_DIR / "check"))
from hf_bundle import (  # noqa: E402
    COMPETITION,
    HALO_URL,
    TEAM_CREDIT,
    BundleFile,
    RepoBundle,
    front_matter,
    guard_table,
    md_table,
    run_cli,
)
from prepare import SYSTEM  # noqa: E402

BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_MODEL_LICENSE = "apache-2.0"
DATASET_LICENSE = "cc-by-sa-4.0"  # say-my-name and Wikipedia rows are CC BY-SA 4.0; UltraChat 200K is MIT
MODEL_REPO = "benjuntilla/Ministral-3-8B-Instruct-2512-name-pronunciation-lora"
DATASET_REPO = "benjuntilla/name-pronunciation-ipa-sft"
RESULTS = EXP_DIR / "eval" / "results"
HELDOUT_BASE = RESULTS / "heldout_base.json"
HELDOUT_TUNED = RESULTS / "heldout_v23-ck1704.json"
GUARD = RESULTS / "general_guard_shared-base_v1.1a-v2.3.json"
GUARD_KEY = "v2.3 vs base"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Held-out files (path under --data-dir, path in the dataset repo, rows, what).
HELDOUT_FILES = (
    ("check_set_v2.jsonl", "heldout/check_set.jsonl", 382, "check set: say-my-name test names, up to 50 per language"),
    ("dataset/test.jsonl", "heldout/test_v2.jsonl", 5673, "v2 test split; the held-out eval samples 600 rows, seed 0"),
    ("dataset_v21/test.jsonl", "heldout/test_v21.jsonl", 5990, "v2.1 test split"),
    ("dataset_v21/fresh_pool.jsonl", "heldout/fresh_pool.jsonl", 10017, "fresh names never used for selection"),
)
TRAIN_FILE = ("sft-v22-mixed/train.jsonl", "train/train.jsonl")
CONTAMINATION_REPORT = ("v22/contamination_sft_v22_mixed.md", "audit/contamination_train.md")

# Check set, 382 names, the v2 prompt, greedy, max 200 tokens (README.md: base from "Training v2", v2.3 from "v2.3
# results"): PER, EM notation-agnostic, EM strict, language accuracy.
CHECK_SET = (
    ("Ministral-3-8B-Instruct-2512 (base)", "tagged", "0.311", "22.3%", "14.4%", "given"),
    ("Ministral-3-8B-Instruct-2512 (base)", "untagged", "0.356", "18.1%", "9.7%", "72.8%"),
    ("+ this LoRA (v2.3, step 1,704)", "tagged", "**0.158**", "**49.5%**", "**44.0%**", "given"),
    ("+ this LoRA (v2.3, step 1,704)", "untagged", "**0.201**", "**44.0%**", "**38.7%**", "**88.5%**"),
)
HELDOUT_METRICS = (
    ("language_acc", "Language accuracy", True),
    ("ipa_per", "IPA PER (lower is better)", False),
    ("ipa_em", "IPA exact match", True),
    ("native_per", "Native-reading PER", False),
    ("english_per", "English-reading PER", False),
    ("english_em", "English-reading exact match", True),
    ("respell_em", "Respelling exact match", True),
)


def heldout_table(base: dict[str, Any], tuned: dict[str, Any]) -> str:
    rows = []
    for key, label, is_rate in HELDOUT_METRICS:
        fmt = (lambda x: f"{100 * x:.1f}%") if is_rate else (lambda x: f"{x:.3f}")
        rows.append((label, base[key]["n"], fmt(base[key]["mean"]), fmt(tuned[key]["mean"])))
    return md_table(("Metric", "Rows", "Base", "+ this LoRA"), rows)


def model_card(
    base: dict[str, Any], tuned: dict[str, Any], guard: dict[str, Any], dataset_repo: str, model_repo: str
) -> str:
    meta = {
        "base_model": BASE_MODEL_ID,
        "library_name": "peft",
        "license": BASE_MODEL_LICENSE,
        "pipeline_tag": "text-generation",
        "datasets": [dataset_repo],
        "tags": [
            "lora",
            "peft",
            "halo",
            "sft",
            "ipa",
            "pronunciation",
            "named-entities",
            "white-circle-halo-competition",
        ],
    }
    check_table = md_table(("System", "Variant", "PER", "EM (agnostic)", "EM (strict)", "Language acc"), CHECK_SET)
    settings = tuned["settings"]
    return (
        front_matter(meta)
        + f"""
# {model_repo.split("/")[1]}

A LoRA adapter for [`{BASE_MODEL_ID}`](https://huggingface.co/{BASE_MODEL_ID}), trained for the
**{COMPETITION}** (track `ft-mistral`). Given the name of a person or place, with or without its language, the model
answers with one JSON object: the language the name is pronounced in, its pronunciation in IPA, and the established
English reading (IPA and a respelling) when there is one.

{TEAM_CREDIT}

## Prompt

System prompt; the user turn is `Name: <name>`, tagged with a second line `Language: <language name> (<code>)`:

```text
{SYSTEM}
```

## Training recipe

Supervised fine-tuning with [Halo]({HALO_URL}) (`experiments/ben-pronunciation/configs/ministral3-8b-pron-lora.yaml`,
run `pron-v2.3`): LoRA r 64, alpha 128 on the attention and MLP projections; learning rate 1e-4, cosine with 32 warmup
steps; 32 rows per step; `max_length` 2048 with `padding_free`; seed 42; loss on the assistant turns only. 1,704 steps
(0.41 epoch, 12.6M completion tokens) over 134,168 training rows, 46.9 min on one H100. The data
([`{dataset_repo}`](https://huggingface.co/datasets/{dataset_repo})) is 101,643 pronunciation rows (say-my-name and
English Wikipedia pronunciation templates) and 33,881 general chat rows from UltraChat 200K (25%).

## Results

Check set (382 rows, 349 IDs, last reading per ID, from say-my-name's test split; greedy decoding;
tagged = language given, untagged = name only; PER = phone
error rate with stress, syllable dots and tie bars dropped):

{check_table}

Separate generation (230 tuned exact matches, not the paired run with 232). Wikipedia and say-my-name
held-out names ({settings["n"]} rows of the v2 test split, seed {settings["seed"]}, stratified by
{settings["stratify"]}, untagged, greedy, max {settings["max_tokens"]} tokens):

{heldout_table(base, tuned)}

General-capability guard (750 items, greedy; base answers and tuned answers from one vLLM engine), tuned − base:

{guard_table(guard)}

No category's 95% interval lies fully below zero. Math is the closest: {guard["math"]["base_only_correct"]} items only the
base answers correctly against {guard["math"]["tuned_only_correct"]} for the adapter (McNemar p
{guard["math"]["mcnemar_p"]:.3f}).

## Contamination checks

`experiments/ben-pronunciation/eval/contamination.py` matches every training name against every held-out name: exact
(same spelling after case and diacritic folding), token (a shared word of 4 or more folded characters outside a list of
function words and titles), near (one edit apart, names of 4 or more characters); general chat rows are checked for
any held-out name mentioned in their text. On the training file, against the check set (382 names), the v2.1 test
split (5,990), the fresh pool (10,017) and the v2 test split (5,673): **0 rows and 0 names on every rule**. The report
is `audit/contamination_train.md` in the dataset repo. These are spelling checks. We found 30 of 5,673 v2
rows that share a Wikidata ID with a source in the prepared mix; the example sets are not entity-disjoint.

## Evaluation

From `experiments/ben-pronunciation/` in the team's Halo checkout, inside the Halo vLLM image on one GPU:

```bash
python3 eval/run_eval.py --eval-file <dataset>/heldout/test_v2.jsonl --n 600 --seed 0 \\
  --model {BASE_MODEL_ID} --lora {model_repo}
```

Without `--lora` it scores the base model on the same rows.

## Intended use

Research on pronouncing names of people and places, e.g. as a front end that hands IPA to a text-to-speech system.
Check readings that matter: a wrong pronunciation of a person's name can offend.

## Limitations

- Phone error rate 0.201 untagged on the check set and 0.216 on held-out names: about one phone in five is wrong.
- Vietnamese is the weakest check-set language (untagged PER 0.409 over 50 names).
- English readings: exact match on {100 * tuned["english_em"]["mean"]:.1f}% of the {tuned["english_em"]["n"]} held-out rows
  that have one.
- Math accuracy on the guard drops {-100 * guard["math"]["diff"]:.1f} points (95% interval
  [{100 * guard["math"]["diff_ci95"][0]:+.1f}, {100 * guard["math"]["diff_ci95"][1]:+.1f}]).
- One training run, one seed.

## License

The base model `{BASE_MODEL_ID}` is released under Apache 2.0; this adapter is released under the same terms. The
pronunciation data is CC BY-SA 4.0. The H4 card labels the separate chat component MIT.
"""
    )


def dataset_card(model_repo: str) -> str:
    meta = {
        "license": DATASET_LICENSE,
        "pretty_name": "Name pronunciation (IPA) SFT mix, v2.2/v2.3",
        "task_categories": ["text-generation"],
        "tags": ["ipa", "pronunciation", "named-entities", "sft", "halo", "white-circle-halo-competition"],
        "configs": [
            {"config_name": "sft", "data_files": [{"split": "train", "path": TRAIN_FILE[1]}]},
            {
                "config_name": "heldout",
                "data_files": [
                    {"split": Path(repo_path).stem, "path": repo_path} for _, repo_path, _, _ in HELDOUT_FILES
                ],
            },
        ],
    }
    heldout_rows = [(f"`{repo}`", f"{n:,}", what) for _, repo, n, what in HELDOUT_FILES]
    return (
        front_matter(meta)
        + f"""
# Name pronunciation (IPA) SFT mix

Training and held-out data of [`{model_repo}`](https://huggingface.co/{model_repo}), made for the
**{COMPETITION}** (track `ft-mistral`) with [Halo]({HALO_URL})'s team experiment `experiments/ben-pronunciation/`.

{TEAM_CREDIT}

## Files

`{TRAIN_FILE[1]}`: 135,524 chat rows (`messages`: system, user, assistant), the file the adapter trained on (sha256
`9182bb27…4673`):

- 101,643 pronunciation rows. The user turn is a name; the assistant turn is the JSON answer (language, IPA, English
  reading and respelling or null). Extra fields: `name`, `native_lang`, `kind` (person or place), `source`
  (`say-my-name` or `wikipedia`). Sources: our own split of the full say-my-name collection
  ([saraelhark/say-my-name](https://huggingface.co/datasets/saraelhark/say-my-name), CC BY-SA 4.0) and the `{{{{IPA}}}}`
  and `{{{{IPAc-en}}}}` pronunciation templates of English Wikipedia articles about people and places (CC BY-SA 4.0),
  extracted with `data/extract_wikipedia.py`.
- 33,881 general chat rows from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
  (MIT, revision `8049631c`), system prompt `You are a helpful assistant.`; rows that mention a held-out name, render
  to over 2,048 tokens or match a GSM8K test question were skipped (`data/make_mixed.py`).

Held-out files (rows: `name`, `kind`, `native_lang`, `native_ipa`, `english_ipa`, `english_respell`, `source`; the check
set: `name`, `lang`, `ipa`, `prompts`):

{md_table(("File", "Rows", "What"), heldout_rows)}

## How it was made

`data/build_splits.py` assigns spelling groups to train, dev, test and fresh pool. Check spellings go to test
(`--pin-test`) even when the rest of an oversized group stays in train. `data/make_sft.py` renders the prompts and
answers and drops every training row that matches a held-out name (`eval/contamination.py`: exact, token and near
rules); `data/make_mixed.py` adds the general rows.

## Contamination checks

On this training file, against the check set, both test splits and the fresh pool, every rule (exact, token and near
on the pronunciation rows, mention on the general rows) matches **0 rows and 0 names**:
`audit/contamination_train.md`. These checks do not test identity. Using the first matching Wikipedia source,
30 of 5,673 v2 evaluation rows share a Wikidata ID with a source in the prepared mix.

## License

CC BY-SA 4.0, inherited from say-my-name and Wikipedia; the UltraChat rows are MIT.
"""
    )


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-repo", default=MODEL_REPO)
    p.add_argument("--dataset-repo", default=DATASET_REPO)
    p.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("/home/ben/halo-logs/pron/v23/adapter"),
        help="v2.3 checkpoint-1704, fetched from the halo-pron Modal Volume",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/ben/halo-logs/pron"),
        help="Local copies of the Volume's /mnt/pron data",
    )


def build(args: argparse.Namespace) -> list[RepoBundle]:
    def load(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    model = RepoBundle(
        name="model",
        repo_id=args.model_repo,
        repo_type="model",
        card=model_card(
            load(HELDOUT_BASE), load(HELDOUT_TUNED), load(GUARD)[GUARD_KEY], args.dataset_repo, args.model_repo
        ),
        files=tuple(BundleFile(args.adapter_dir / f, f) for f in ADAPTER_FILES),
    )
    dataset = RepoBundle(
        name="dataset",
        repo_id=args.dataset_repo,
        repo_type="dataset",
        card=dataset_card(args.model_repo),
        files=(
            BundleFile(args.data_dir / TRAIN_FILE[0], TRAIN_FILE[1]),
            *(BundleFile(args.data_dir / src, repo) for src, repo, _, _ in HELDOUT_FILES),
            BundleFile(args.data_dir / CONTAMINATION_REPORT[0], CONTAMINATION_REPORT[1]),
        ),
    )
    return [model, dataset]


if __name__ == "__main__":
    sys.exit(run_cli(__doc__.split("\n", 1)[0], Path("/tmp/hf-preview/ben-pronunciation"), add_arguments, build))
