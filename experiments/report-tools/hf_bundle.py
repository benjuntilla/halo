"""Shared pieces of the HuggingFace bundle scripts (`experiments/*/scripts/prepare_hf_bundle.py`).

A bundle is one Hub repo: its README card and the local files it uploads. `run_cli` writes a preview of every bundle
(card + manifest.json with sizes and sha256) and, only with --upload, pushes each bundle in one commit per repo.
A repo the upload creates is private unless --public is given; an existing repo keeps its visibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COMPETITION = "White Circle Halo Competition"
TEAM = "Ben Juntilla, Daniel Lee, Ash Srivastava"
TEAM_CREDIT = (
    f"Team: {TEAM} (team lead [@benjuntilla](https://github.com/benjuntilla), "
    "[@Kl527](https://github.com/Kl527), [@ashworks1706](https://github.com/ashworks1706))."
)
HALO_URL = "https://github.com/whitecircle/halo"


@dataclass(frozen=True)
class BundleFile:
    source: Path
    path_in_repo: str


@dataclass(frozen=True)
class RepoBundle:
    name: str  # preview subdirectory, e.g. "model" or "dataset"
    repo_id: str
    repo_type: str  # "model" or "dataset"
    card: str
    files: tuple[BundleFile, ...]


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _yaml_lines(value: Any, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict | list) and item:
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(item)}")
    else:
        for item in value:
            if isinstance(item, dict):
                sub = _yaml_lines(item, indent + 2)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    return lines


def front_matter(meta: dict[str, Any]) -> str:
    """The card's YAML metadata block; strings are JSON-quoted, which YAML reads as plain strings."""
    return "---\n" + "\n".join(_yaml_lines(meta, 0)) + "\n---\n"


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt_ci(diff: float, ci: Sequence[float]) -> str:
    """'+0.012 [−0.004, +0.030]', with a true minus sign as in the team's reports."""
    return f"{diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]".replace("-", "−")


def guard_table(guard: dict[str, dict[str, Any]]) -> str:
    """Tuned − base per category from a general-guard summary (eval/general_guard.py's JSON)."""
    names = {
        "math": "Math",
        "instruction": "Instruction (IFEval)",
        "knowledge": "Knowledge (MMLU)",
        "tool_use": "Tool use (BFCL)",
        "overall": "Overall",
    }
    rows = [
        (names[k], v["n"], f"{v['base_acc']:.3f}", f"{v['tuned_acc']:.3f}", fmt_ci(v["diff"], v["diff_ci95"]))
        for k, v in guard.items()
    ]
    return md_table(("Category", "Items", "Base", "Tuned", "Tuned − base, 95% CI"), rows)


def card_problems(bundle: RepoBundle) -> list[str]:
    """What the card lacks of the competition's requirements (AGENTS.md: cards say they are for the competition)."""
    problems = []
    for needed in (COMPETITION, TEAM, "license:"):
        if needed not in bundle.card:
            problems.append(f"{bundle.name}: card does not mention {needed!r}")
    if bundle.repo_type == "model" and "base_model:" not in bundle.card:
        problems.append(f"{bundle.name}: model card has no base_model")
    return problems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(bundle: RepoBundle) -> dict[str, Any]:
    files = []
    for bf in bundle.files:
        entry: dict[str, Any] = {"path_in_repo": bf.path_in_repo, "source": str(bf.source)}
        if bf.source.is_file():
            entry.update(bytes=bf.source.stat().st_size, sha256=sha256_file(bf.source))
        else:
            entry["missing"] = True
        files.append(entry)
    return {"repo_id": bundle.repo_id, "repo_type": bundle.repo_type, "files": files}


def write_preview(bundle: RepoBundle, out_dir: Path) -> dict[str, Any]:
    """Write <out_dir>/<name>/README.md and manifest.json; return the manifest."""
    target = out_dir / bundle.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "README.md").write_text(bundle.card, encoding="utf-8")
    man = manifest(bundle)
    (target / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def upload(bundle: RepoBundle, private: bool) -> str:
    """Push the card and files to the Hub in one commit; return the commit URL."""
    # Imported here so that the dry run (the default) needs no package beyond the standard library.
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

    api = HfApi()
    api.create_repo(bundle.repo_id, repo_type=bundle.repo_type, private=private, exist_ok=True)
    ops = [CommitOperationAdd("README.md", bundle.card.encode("utf-8"))]
    ops += [CommitOperationAdd(bf.path_in_repo, str(bf.source)) for bf in bundle.files]
    info = api.create_commit(
        bundle.repo_id, ops, repo_type=bundle.repo_type, commit_message=f"{COMPETITION}: card and files"
    )
    return str(info.commit_url)


def run_cli(
    description: str,
    default_out: Path,
    add_arguments: Callable[[argparse.ArgumentParser], None],
    build: Callable[[argparse.Namespace], list[RepoBundle]],
    argv: Sequence[str] | None = None,
) -> int:
    """Parse the shared flags and the caller's, build the bundles and preview or upload them; return the exit code.

    A card that misses a competition requirement fails both modes. A missing local file is reported in the dry run
    and fails --upload.
    """
    p = argparse.ArgumentParser(description=description)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="Write the preview only (default)")
    mode.add_argument("--upload", action="store_true", help="Create or update the Hub repos (needs a write token)")
    p.add_argument("--public", action="store_true", help="With --upload: create missing repos as public")
    p.add_argument("--out-dir", type=Path, default=default_out, help="Preview directory")
    add_arguments(p)
    args = p.parse_args(argv)

    bundles = build(args)
    problems = [msg for b in bundles for msg in card_problems(b)]
    missing = []
    for b in bundles:
        man = write_preview(b, args.out_dir)
        missing += [f"{b.name}: {f['source']}" for f in man["files"] if f.get("missing")]
        size = sum(f.get("bytes", 0) for f in man["files"])
        print(f"{b.repo_type} {b.repo_id}: {len(man['files'])} files, {size / 1e6:.1f} MB -> {args.out_dir / b.name}")  # noqa: T201
    for msg in problems:
        print(f"PROBLEM {msg}")  # noqa: T201
    for msg in missing:
        print(f"MISSING local file {msg}")  # noqa: T201
    if problems or (args.upload and missing):
        return 1
    if not args.upload:
        print("Dry run: nothing uploaded. Re-run with --upload to push.")  # noqa: T201
        return 0
    for b in bundles:
        print(f"uploaded {b.repo_id}: {upload(b, private=not args.public)}")  # noqa: T201
    return 0
