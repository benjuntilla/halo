#!/bin/sh
# Compare the base and v2.3 adapter in the public Halo vLLM image on one GPU.
set -eu

seed=${1:-0}
case "$seed" in
    *[!0-9]*) printf 'Usage: bash %s [seed]\n' "$0" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { printf 'Usage: bash %s [seed]\n' "$0" >&2; exit 2; }
cd "$(dirname -- "$0")"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
out=$(mktemp -d /tmp/halo-pron-judge.XXXXXXXX)
printf 'Outputs: %s\n' "$out"
# The Hub revisions and sha256 of the files the published numbers were measured with; a mismatch stops the run.
inputs=$(python3 - <<'PY'
from hashlib import sha256
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def check(path: Path, expected: str) -> None:
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"{path.name} does not match the measured file")


eval_file = Path(hf_hub_download(
    "benjuntilla/name-pronunciation-ipa-sft",
    "heldout/test_v2.jsonl",
    repo_type="dataset",
    revision="630bca9d182b887bfa98f6cf821c4eaa10ae3aad",
    token=False,
))
check(eval_file, "0be03b5dd1b04611304f27d2e85638e6f5413dac70e8f4986368b4c58453e44c")
adapter = Path(snapshot_download(
    "benjuntilla/Ministral-3-8B-Instruct-2512-name-pronunciation-lora",
    revision="6f28fb3428d56b8e639d04ed13553cf972c98b16",
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    token=False,
))
check(adapter / "adapter_config.json", "6f4b9f0467f39872310e4badba9cdd2a3021819fa55371c2ff75b4c08a4e60d9")
check(adapter / "adapter_model.safetensors", "357408aa9b3543a2fbd57a5ffca39f92158ad91336355c590e9c06c30d90317f")
print(eval_file)
print(adapter)
PY
)
eval_file=$(printf '%s\n' "$inputs" | sed -n 1p)
adapter=$(printf '%s\n' "$inputs" | sed -n 2p)
for side in base tuned; do
    set --
    if [ "$side" = tuned ]; then set -- --lora "$adapter"; fi
    python3 run_eval.py --eval-file "$eval_file" --n 600 --seed "$seed" \
        --out "$out/$side.jsonl" --summary "$out/$side.json" "$@"
done
python3 paired_eval.py --base "$out/base.jsonl" --tuned "$out/tuned.jsonl" --summary "$out/paired.json"
