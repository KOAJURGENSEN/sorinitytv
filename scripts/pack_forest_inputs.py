#!/usr/bin/env python3
"""Bundle what ``scripts/train.py`` needs into one zip for Colab.

    scripts/pack_forest_inputs.py                       # -> work/forest_inputs.zip
    scripts/pack_forest_inputs.py --push                # ...and upload it to Hugging Face

The zip holds ``work/features/*.npz``, ``labels/labels.jsonl``, ``src/``,
``scripts/`` and ``pyproject.toml`` laid out as in the repo, so on Colab
``scripts/train.py`` runs unchanged from the unzipped folder
(``notebooks/sorinity_forest_colab.ipynb``). No audio: the features are all the
forest reads, ~1.4 GB against 15 GB of FLAC.

It also writes ``work/sorinity_code.zip`` (``src/``, ``scripts/``,
``pyproject.toml`` only, under a megabyte) for ``sorinity_ensemble.ipynb``,
which needs the code but none of the features.

``--push`` uploads both, to ``forest/forest_inputs.zip`` and
``code/sorinity_code.zip`` in the same private dataset the mn10+GRU notebook
reads (needs ``huggingface_hub`` and a login or ``HF_TOKEN``).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "kdawgydawg/sorinity-training-data"
REPO_PATH = "forest/forest_inputs.zip"
CODE_REPO_PATH = "code/sorinity_code.zip"


def _code_members() -> list[tuple[Path, str]]:
    out = [(ROOT / "pyproject.toml", "pyproject.toml")]
    for top in ("src", "scripts"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                out.append((p, p.relative_to(ROOT).as_posix()))
    return out


def _members(features: Path, labels: Path) -> list[tuple[Path, str]]:
    out = [(p, f"work/features/{p.name}") for p in sorted(features.glob("*.npz"))]
    out.append((labels, "labels/labels.jsonl"))
    return out + _code_members()


def _write_zip(dest: Path, members: list[tuple[Path, str]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w") as zf:
        for path, arcname in members:
            # .npz is already a zip; deflating it again only costs time.
            method = zipfile.ZIP_STORED if path.suffix == ".npz" else zipfile.ZIP_DEFLATED
            zf.write(path, arcname, compress_type=method)
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--features", default=ROOT / "work/features", type=Path)
    parser.add_argument("--labels", default=ROOT / "labels/labels.jsonl", type=Path)
    parser.add_argument("--out", default=ROOT / "work/forest_inputs.zip", type=Path)
    parser.add_argument("--push", action="store_true", help="upload to Hugging Face")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="HF dataset for --push")
    args = parser.parse_args()

    npz = list(args.features.glob("*.npz"))
    if not npz:
        print(f"no features in {args.features}: run scripts/features.py first")
        return 1
    if not args.labels.exists():
        print(f"no labels at {args.labels}: run scripts/ingest_labels.py first")
        return 1

    _write_zip(args.out, _members(args.features, args.labels))
    print(f"wrote {args.out}: {len(npz)} segment(s) of features, "
          f"{args.out.stat().st_size / 1024**3:.2f} GB")
    code_zip = args.out.with_name("sorinity_code.zip")
    _write_zip(code_zip, _code_members())
    print(f"wrote {code_zip}: code only, {code_zip.stat().st_size / 1024:.0f} KB")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(args.out), path_in_repo=REPO_PATH,
            repo_id=args.repo, repo_type="dataset",
            commit_message=f"forest inputs: {len(npz)} segments",
        )
        print(f"pushed to {args.repo}:{REPO_PATH}")
        api.upload_file(
            path_or_fileobj=str(code_zip), path_in_repo=CODE_REPO_PATH,
            repo_id=args.repo, repo_type="dataset", commit_message="sorinity code",
        )
        print(f"pushed to {args.repo}:{CODE_REPO_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
