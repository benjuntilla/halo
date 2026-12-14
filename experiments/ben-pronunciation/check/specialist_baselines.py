"""Specialist G2P baselines on the check set, run on CPU: tag-free pipelines that put a language-ID front end before
a tagged G2P model, and CharsiuG2P's own tag-free mode.

Language ID (restricted to the check set's eight languages, the only ones say-my-name-byt5 knows):
  langid    langid.py (Lui & Baldwin 2012), a general text LID
  fasttext  fastText LID-218 (NLLB Team 2022, facebook/fasttext-language-identification), a general text LID;
            the most likely of the eight languages (only with --fasttext-lid)
  namenb    character 1-5-gram naive Bayes trained on say-my-name's train split (names only, same data as our SFT)
  NAME      --lid-preds NAME=pred.jsonl: the language an untagged LLM run guessed (score.py's input format); a guess
            outside the eight falls back to namenb's
G2P back ends, fed the predicted language:
  byt5      saraelhark/say-my-name-byt5-small, decoded exactly as modal_check.py does ("<lang>: name", max_length 64)
  charsiu   charsiu/g2p_multilingual_byT5_small_100, decoded as its README does ("<iso639-3>: name", greedy,
            add_special_tokens=False, max_length 50); "<unk>: name" is its tag-free mode
  espeak    espeak-ng with the predicted voice
  epitran   Epitran (Mortensen et al. 2018) rule-based G2P, lang-script code per language (EPITRAN_CODE)
  transphone  Transphone's multilingual neural G2P (Li et al. 2022); it maps the ISO 639-1 code to its own ISO 639-3
            tag (ar -> arb, de -> deu, ...; all eight are trained languages). Its tokenizer would hand
            spa/deu/ita/fra/vie to Epitran, so the model is called directly

  python specialist_baselines.py --check-set check_set.jsonl --train train.tsv --fasttext-lid model.bin --out-dir DIR
Writes pred_<lid>+<g2p>.jsonl (variant "untagged") for every --g2p back end, and pred_<g2p>.jsonl (variant
"tagged", the true language) for charsiu, epitran and transphone, in the format score.py reads; pred_charsiu.jsonl
also holds CharsiuG2P's "<unk>" run as variant "untagged". byt5 and espeak have their tagged runs in modal_check.py
and espeak_baseline.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

LANGS = ["ar", "de", "es", "fr", "it", "pl", "tr", "vi"]
LID218_LANG = {"arb": "ar", "deu": "de", "spa": "es", "fra": "fr", "ita": "it", "pol": "pl", "tur": "tr", "vie": "vi"}
CHARSIU_TAG = {"ar": "ara", "de": "ger", "es": "spa", "fr": "fra", "it": "ita", "pl": "pol", "tr": "tur", "vi": "vie-n"}
EPITRAN_CODE = {"ar": "ara-Arab", "de": "deu-Latn", "es": "spa-Latn", "fr": "fra-Latn", "it": "ita-Latn", "pl": "pol-Latn",
                "tr": "tur-Latn", "vi": "vie-Latn"}


class NameNaiveBayes:
    """Multinomial naive Bayes over character 1-5-grams of "^name$", add-one smoothing."""

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self.counts: dict[str, Counter] = defaultdict(Counter)
        prior = Counter(lang for _, lang in pairs)
        for name, lang in pairs:
            self.counts[lang].update(self.grams(name))
        self.log_prior = {lang: math.log(n / len(pairs)) for lang, n in prior.items()}
        self.totals = {lang: sum(c.values()) for lang, c in self.counts.items()}
        self.vocab = len(set().union(*self.counts.values()))

    @staticmethod
    def grams(name: str) -> list[str]:
        s = f"^{name.lower()}$"
        return [s[i:i + n] for n in range(1, 6) for i in range(len(s) - n + 1)]

    def predict(self, name: str) -> str:
        def score(lang: str) -> float:
            c, t = self.counts[lang], self.totals[lang] + self.vocab
            return self.log_prior[lang] + sum(math.log((c[g] + 1) / t) for g in self.grams(name))
        return max(self.log_prior, key=score)


def lid_predictions(rows: list[dict], train: Path, fasttext_lid: Path | None,
                    lid_preds: list[str]) -> dict[str, list[str]]:
    import langid

    langid.set_languages(LANGS)
    with train.open(encoding="utf-8") as f:
        nb = NameNaiveBayes([(r["name"], r["lang"]) for r in csv.DictReader(f, delimiter="\t")])
    names = [r["name"] for r in rows]
    lids = {"langid": [langid.classify(n)[0] for n in names], "namenb": [nb.predict(n) for n in names]}
    if fasttext_lid is not None:
        import fasttext

        ft = fasttext.load_model(str(fasttext_lid))

        def ft_best(name: str) -> str:
            labels, _ = ft.predict(name, k=-1)  # every label ("__label__deu_Latn"), most likely first
            return next(LID218_LANG[label[9:12]] for label in labels if label[9:12] in LID218_LANG)

        lids["fasttext"] = [ft_best(n) for n in names]
    for spec in lid_preds:
        lid, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            guess = {pr["id"]: (pr.get("language") or "")[:2] for pr in map(json.loads, f) if pr["variant"] == "untagged"}
        lids[lid] = [guess[r["id"]] if guess[r["id"]] in LANGS else nb_lang for r, nb_lang in zip(rows, lids["namenb"])]
    return lids


def seq2seq(model_id: str, inputs: list[str], max_length: int, special_tokens: bool) -> list[str]:
    """Greedy decoding. Both checkpoints use google/byt5-small's byte tokenizer unchanged; loading it from there
    sidesteps say-my-name's transformers-5 tokenizer_config, which transformers 4 cannot parse. That checkpoint's
    config also says tie_word_embeddings=true while it ships its own lm_head.weight (ByT5 never ties); transformers 4
    would tie the head to the input embeddings and decode garbage, so the override keeps the shipped head."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/byt5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, tie_word_embeddings=False).eval()
    out: list[str] = []
    with torch.no_grad():
        for i in range(0, len(inputs), 32):
            enc = tok(inputs[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=special_tokens)
            out += tok.batch_decode(model.generate(**enc, num_beams=1, max_length=max_length), skip_special_tokens=True)
    return out


def byt5(names: list[str], langs: list[str]) -> list[str]:
    model = "saraelhark/say-my-name-byt5-small"
    return seq2seq(model, [f"{lang}: {n}" for n, lang in zip(names, langs)], 64, True)


def charsiu_tagged(names: list[str], tags: list[str]) -> list[str]:
    return seq2seq("charsiu/g2p_multilingual_byT5_small_100", [f"<{t}>: {n}" for n, t in zip(names, tags)], 50, False)


def charsiu(names: list[str], langs: list[str]) -> list[str]:
    return charsiu_tagged(names, [CHARSIU_TAG[lang] for lang in langs])


def espeak(names: list[str], langs: list[str]) -> list[str]:
    def run(name: str, voice: str) -> str:
        return subprocess.run(["espeak-ng", "-q", "--ipa", "-v", voice, name], capture_output=True, text=True,
                              check=True).stdout
    return [" ".join(run(n, lang).split()) for n, lang in zip(names, langs)]


def epitran(names: list[str], langs: list[str]) -> list[str]:
    import epitran as ep

    models = {lang: ep.Epitran(EPITRAN_CODE[lang]) for lang in set(langs)}
    return [models[lang].transliterate(n) for n, lang in zip(names, langs)]


def transphone(names: list[str], langs: list[str]) -> list[str]:
    from transphone.g2p import read_g2p

    model = read_g2p()  # downloads the 042801_base checkpoint on first use
    return ["".join(model.inference(n, lang)) for n, lang in zip(names, langs)]


def transphone_knows(lang: str) -> bool:
    """Whether Transphone accepts an ISO 639-1 code (it falls back to its nearest trained languages if untrained)."""
    from phonepiece.lang import normalize_lang_id

    try:
        normalize_lang_id(lang)
    except (AssertionError, KeyError):
        return False
    return True


G2P = {"byt5": byt5, "charsiu": charsiu, "espeak": espeak, "epitran": epitran, "transphone": transphone}


def write(path: Path, rows: list[dict], variant: str, ipas: list[str], langs: list[str], mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as f:
        for r, ipa, lang in zip(rows, ipas, langs, strict=True):
            f.write(json.dumps({"id": r["id"], "variant": variant, "ipa": ipa, "language": lang}, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-set", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True, help="say-my-name splits/train.tsv")
    p.add_argument("--fasttext-lid", type=Path, default=None,
                   help="model.bin from facebook/fasttext-language-identification (adds the fasttext LID)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lid-preds", nargs="*", default=[], metavar="NAME=PRED_JSONL",
                   help="also put the language an untagged LLM run guessed in front of each back end")
    p.add_argument("--only-lid-preds", action="store_true",
                   help="run only the --lid-preds pipelines (no other LID, no tagged runs)")
    p.add_argument("--g2p", nargs="+", choices=sorted(G2P), default=["byt5", "charsiu"],
                   help="back ends behind every LID (espeak needs espeak-ng on PATH)")
    args = p.parse_args()
    rows = [json.loads(line) for line in args.check_set.open(encoding="utf-8")]
    names, gold = [r["name"] for r in rows], [r["lang"] for r in rows]

    lids = lid_predictions(rows, args.train, args.fasttext_lid, args.lid_preds)
    llm_lids = {spec.split("=", 1)[0] for spec in args.lid_preds}
    for lid, langs in lids.items():
        if args.only_lid_preds and lid not in llm_lids:
            continue
        print(f"{lid:9s} language accuracy {sum(a == b for a, b in zip(langs, gold)) / len(rows):.1%}")
        for g2p in args.g2p:
            write(args.out_dir / f"pred_{lid}+{g2p}.jsonl", rows, "untagged", G2P[g2p](names, langs), langs)
    if args.only_lid_preds:
        return

    for g2p in set(args.g2p) - {"byt5", "espeak"}:
        write(args.out_dir / f"pred_{g2p}.jsonl", rows, "tagged", G2P[g2p](names, gold), gold)
    if "charsiu" in args.g2p:
        write(args.out_dir / "pred_charsiu.jsonl", rows, "untagged", charsiu_tagged(names, ["unk"] * len(rows)),
              [""] * len(rows), mode="a")


if __name__ == "__main__":
    main()
