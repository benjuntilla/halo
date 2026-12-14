"""Train and evaluate a tag-free google/byt5-small baseline on Modal (1x H100).

Input: `<name>` -> target: `<lang>: <ipa>`, trained on the exact same clean say-my-name
SFT split (`/mnt/pron/sft-clean/{train,dev}.jsonl`, 20,632 train / 2,601 dev, zero overlap
with check_set or test.tsv) that Ministral 3 8B v1-clean and v1.1(a) trained on.

Recipe matches saraelhark/say-my-name (AdamW lr 3e-4, batch size 32, 8 epochs, seed 13,
fp32, keeping the best dev-PER epoch).

  cd experiments/ben-pronunciation/check
  varlock run --path ../../ben-cpt-poker -- modal run modal_byt5_tagfree.py::main \
      --out /home/ben/halo-logs/pron/specialists/pred_byt5-tagfree.jsonl
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

CHECK_DIR = Path(__file__).resolve().parent
app = modal.App("halo-pron-byt5-tagfree")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/pron/hf", "TMPDIR": "/mnt/pron/tmp"})
    .add_local_file(str(CHECK_DIR / "ipa_metrics.py"), remote_path="/root/ipa_metrics.py")
)
volume = modal.Volume.from_name("halo-pron", create_if_missing=True, version=2)


def _hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token"))
    if token_path.is_file():
        return token_path.read_text(encoding="utf-8").strip()
    raise RuntimeError("No HuggingFace token: set HF_TOKEN through varlock or run `hf auth login`.")


HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _hf_token()})


def _parse_lang_ipa(text: str) -> tuple[str, str]:
    if ": " in text:
        lang, ipa = text.split(": ", 1)
        return lang.strip()[:2], ipa.strip()
    if ":" in text:
        lang, ipa = text.split(":", 1)
        return lang.strip()[:2], ipa.strip()
    return "", text.strip()


def _load_sft_pairs(path: Path) -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ans = json.loads(d["messages"][-1]["content"])
            pairs.append((d["name"], ans["language"], ans["ipa"]))
    return pairs


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/pron": volume},
    secrets=[HF_SECRET],
    timeout=2 * 3600,
)
def train_and_predict(
    check_rows_json: str,
    train_vol_path: str = "/mnt/pron/sft-clean/train.jsonl",
    dev_vol_path: str = "/mnt/pron/sft-clean/dev.jsonl",
    out_vol_dir: str = "/mnt/pron/checkpoints/byt5-small-tagfree",
    model_name: str = "google/byt5-small",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 13,
    eval_limit: int = 400,
) -> dict:
    import sys

    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    sys.path.insert(0, "/root")
    from ipa_metrics import score as score_ipa

    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda"

    train_pairs = _load_sft_pairs(Path(train_vol_path))
    dev_pairs = _load_sft_pairs(Path(dev_vol_path))
    print(f"[byt5-tagfree] train={len(train_pairs)} dev={len(dev_pairs)} model={model_name} epochs={epochs} lr={lr}")

    # Stratified dev sample by language
    by_lang: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for p in dev_pairs:
        by_lang[p[1]].append(p)
    dev_eval: list[tuple[str, str, str]] = []
    per_lang = max(1, eval_limit // max(1, len(by_lang)))
    eval_rng = random.Random(seed)
    for lang in sorted(by_lang):
        rows = by_lang[lang]
        dev_eval.extend(eval_rng.sample(rows, min(per_lang, len(rows))))
    print(f"[byt5-tagfree] dev eval sample: {len(dev_eval)} rows across {len(by_lang)} langs")

    tok = AutoTokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    out_dir = Path(out_vol_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_args = {
        "model_name": model_name,
        "train_vol_path": train_vol_path,
        "dev_vol_path": dev_vol_path,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "format": "input=<name>, target=<lang>: <ipa>",
    }
    (out_dir / "train_args.json").write_text(json.dumps(train_args, indent=2), encoding="utf-8")

    def generate_batch(names: list[str]) -> list[str]:
        model.eval()
        preds: list[str] = []
        with torch.no_grad():
            for i in range(0, len(names), 64):
                enc = tok(names[i : i + 64], return_tensors="pt", padding=True).to(device)
                gen = model.generate(**enc, num_beams=1, max_length=64)
                preds.extend(tok.batch_decode(gen, skip_special_tokens=True))
        return preds

    history: list[dict] = []
    best_per = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(order), batch_size):
            batch = [train_pairs[j] for j in order[i : i + batch_size]]
            inputs = [name for name, _, _ in batch]
            targets = [f"{lang}: {ipa}" for _, lang, ipa in batch]
            enc = tok(text=inputs, text_target=targets, return_tensors="pt", padding=True, truncation=True).to(device)
            labels = enc["labels"].masked_fill(enc["labels"] == tok.pad_token_id, -100)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            total_loss += out.loss.item()
            n_batches += 1

        raw_dev = generate_batch([n for n, _, _ in dev_eval])
        pers, ems, lang_oks = [], [], []
        for raw, (_, glang, gipa) in zip(raw_dev, dev_eval, strict=True):
            plang, pipa = _parse_lang_ipa(raw)
            per, em = score_ipa(pipa, gipa, agnostic=True)
            pers.append(per)
            ems.append(em)
            lang_oks.append(plang == glang)
        mean_per = sum(pers) / len(pers)
        mean_em = sum(ems) / len(ems)
        mean_lang = sum(lang_oks) / len(lang_oks)
        dt = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_batches, 1),
            "dev_per": mean_per,
            "dev_em": mean_em,
            "dev_lang_acc": mean_lang,
            "seconds": round(dt, 1),
        }
        history.append(rec)
        print(
            f"[epoch {epoch}/{epochs}] {dt:.0f}s loss={rec['train_loss']:.4f} "
            f"dev_PER={mean_per:.3f} dev_EM={mean_em:.1%} dev_lang={mean_lang:.1%}"
        )
        if mean_per < best_per:
            best_per = mean_per
            best_epoch = epoch
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            print(f"  -> new best epoch {epoch} saved to {out_dir}")

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best checkpoint and predict on check_set
    model = T5ForConditionalGeneration.from_pretrained(out_dir).to(device).eval()
    check_rows = json.loads(check_rows_json)
    raw_check = generate_batch([r["name"] for r in check_rows])
    preds = []
    for r, raw in zip(check_rows, raw_check, strict=True):
        plang, pipa = _parse_lang_ipa(raw)
        preds.append({"id": r["id"], "variant": "untagged", "language": plang, "ipa": pipa, "raw": raw})
    volume.commit()
    return {"best_epoch": best_epoch, "best_dev_per": best_per, "history": history, "preds": preds}


@app.local_entrypoint()
def main(
    out: str = "/home/ben/halo-logs/pron/specialists/pred_byt5-tagfree.jsonl",
    check_set: str = "/home/ben/halo-logs/pron/check_set.jsonl",
    epochs: int = 8,
) -> None:
    rows = [json.loads(l) for l in Path(check_set).read_text(encoding="utf-8").splitlines() if l.strip()]
    res = train_and_predict.remote(json.dumps(rows, ensure_ascii=False), epochs=epochs)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in res["preds"]), encoding="utf-8")
    hist_path = out_path.with_suffix(".history.json")
    hist_path.write_text(json.dumps(res["history"], indent=2) + "\n", encoding="utf-8")
    print(f"best epoch {res['best_epoch']} (dev PER {res['best_dev_per']:.3f}); wrote {len(res['preds'])} preds -> {out}")
