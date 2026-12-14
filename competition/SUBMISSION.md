# Tag-free name pronunciation with Ministral 3

`ft-mistral` · `mistralai/Ministral-3-8B-Instruct-2512-BF16`

Public branch: `ft-mistral-pronunciation-final` · [Writeup](https://huggingface.co/spaces/benjuntilla/halo-name-pronunciation) · [Adapter](https://huggingface.co/benjuntilla/Ministral-3-8B-Instruct-2512-name-pronunciation-lora) · [Data and credits](https://huggingface.co/datasets/benjuntilla/name-pronunciation-ipa-sft/blob/main/DATA-NOTICE.md)

## What changed and why

Readers may know only the spelling. Our Halo 1.3.0 text LoRA predicts language and IPA from a name, plus English IPA and respelling where available. Modal ran v2.3 SFT to step 1,704 on one H100. OpenRouter supplied comparison models only.

We split the full `saraelhark/say-my-name` collection and English Wikipedia readings ourselves. We used Wikidata and Wikipedia's respelling key. We reserved the 382-row check, not the whole upstream test split. The prepared v2.2 mix was 75% pronunciation and 25% filtered `HuggingFaceH4/ultrachat_200k` before splitting and early stopping.

## Historical Modal results

| Row seed | 0 | 1 | 2 |
|---|---|---|---|
| Mean IPA phone error rate, base → v2.3 | 0.3414 → 0.2157 | 0.3347 → 0.2012 | 0.3449 → 0.2042 |
| Rows sharing Wikidata IDs with the prepared mix | 1 | 1 | 2 |

Both models saw the same 600 rows per draw. PER averages edits per reference phone across rows and ignores stress and some notation differences. Missing IPA scores 1. We use native IPA when available, otherwise English. Draw 0 gave 232 tuned exact matches versus 230 in a separate generation.

Cold Sol rerun 3954419 on draw 0 gave PER of 0.3421 for base and 0.2167 for v2.3. The command took 344 seconds on one H100.

Name and chat checks found no matches. Yet 30 of 5,673 pool rows share Wikidata IDs with the prepared mix under different spellings, English-only versus native-only. All possible sources give an upper bound of 31, with unchanged draw counts. We kept every row. A 424-row draw-0 comparison informed selection. The draws overlap. Eligibility remains unresolved.

Math accuracy fell from 0.956 to 0.928 on the shared guard. Only v2.3 passed among the two adapters, after failing math separately. It trailed v1.1 (a) on the check, which used the last reading per ID. Using each row's own reading changes 33 references and reduces tuned exact matches from 168 to 164. No listening benefit was established.

## Paired evaluation

From the submission root on one H100 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`:

```bash
bash experiments/ben-pronunciation/eval/judge_pair.sh 0
```

Use 1 or 2 for later draws. Greedy decoding keeps generation seed 0. Only adapter and data are pinned. The judge scores both models from this branch and is absent at `base_commit`. The three paired draws are not independent tests. Training used seed 42, the [source YAML](../experiments/ben-pronunciation/configs/ministral3-8b-pron-lora.yaml), `finetune.command` overrides and a staged Modal Volume. Training replay is unverified.

## Acknowledgment

- Rules read and accepted by: @benjuntilla, 2026-12-07
