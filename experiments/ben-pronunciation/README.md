# Predicting name pronunciation without a language tag

[Writeup](https://huggingface.co/spaces/benjuntilla/halo-name-pronunciation) · [Adapter](https://huggingface.co/benjuntilla/Ministral-3-8B-Instruct-2512-name-pronunciation-lora) · [Data](https://huggingface.co/datasets/benjuntilla/name-pronunciation-ipa-sft) · [Run record](../../competition/submission.yaml)

From the repository root in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one H100:

```sh
bash experiments/ben-pronunciation/eval/judge_pair.sh 0
```

This compares the base model and adapter on the same 600 rows. Change the final argument to `1` or `2` for the other draws. The draws overlap. The script downloads the public inputs and prints the output directory under `/tmp`. It pins the adapter and evaluation data but resolves the base model by name. The observed base revision was `fb3313d27dd71163eb24636a1845883489b542f2`.

`data/` prepares the examples. `configs/` contains the Halo recipe and Modal launcher. The training command in the run record used a staged volume, not the public evaluation environment. `eval/results/` contains aggregate results. The shared general capability check is in [general_guard.py](../ben-cpt-poker/eval/general_guard.py). The auxiliary `check/` comparisons are separate from the paired evaluation. The [model card](https://huggingface.co/benjuntilla/Ministral-3-8B-Instruct-2512-name-pronunciation-lora/blob/4bc1826ce0300eee247998daeda07e5dd186fd90/README.md) distinguishes the generations and scoring rules. The original packaging script does not regenerate subsequent documentation edits.

## Sources and changes

We adapted readings from English Wikipedia contributors and saraelhark's say-my-name collection, which draws on Wiktionary contributors. See the [credits, changes and license terms](https://huggingface.co/datasets/benjuntilla/name-pronunciation-ipa-sft/blob/b45ee1af16e3e7e3d3b1164d1b1038ea8000cec4/DATA-NOTICE.md) and [article and contributor history index](https://huggingface.co/datasets/benjuntilla/name-pronunciation-ipa-sft/resolve/b45ee1af16e3e7e3d3b1164d1b1038ea8000cec4/wikipedia-credits.tsv.gz). The adapted pronunciation data use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Wikidata supplied entity metadata. The UltraChat component has separate terms.

`data/extract_wikipedia.py` converts template arguments to readings. `data/respell.py` implements the English respelling conventions in Python. We used the following work by English Wikipedia contributors. We did not record exact page revisions.

- [IPA template](https://en.wikipedia.org/wiki/Template:IPA), [IPAc-en template](https://en.wikipedia.org/wiki/Template:IPAc-en) and [module](https://en.wikipedia.org/wiki/Module:IPAc-en), including [phonemes](https://en.wikipedia.org/wiki/Module:IPAc-en/phonemes) and [pronunciation](https://en.wikipedia.org/wiki/Module:IPAc-en/pronunciation).
- [Respell template](https://en.wikipedia.org/wiki/Template:Respell), [module](https://en.wikipedia.org/wiki/Module:Respell) and [respelling key](https://en.wikipedia.org/wiki/Help:Pronunciation_respelling_key).

`data/lang_codes.py` derives the 204 ISO mappings from `iso_639-3.json` and `iso_639-2.json` in Debian [iso-codes](https://salsa.debian.org/iso-codes-team/iso-codes). The exact package version is unknown. See the [Debian copyright notice](notices/iso-codes-copyright) and [LGPL 2.1](notices/LGPL-2.1.txt). The separate macro-language map is not part of that attribution.
