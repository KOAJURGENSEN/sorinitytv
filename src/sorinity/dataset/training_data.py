"""The curated ``training_data/`` layout, shared with the mn10+GRU notebook.

    training_data/
      recording/<stem>.flac        the recorder's segment, losslessly compressed
      recording/<stem>.json        its sidecar, unchanged
      labels/<genre>/<stem>_labels.txt

The FLACs are never unpacked to disk: :func:`~sorinity.dataset.index.load_segments`
accepts them and soundfile decodes them block by block as features are read.

**The genre folder is the grouping key.** The hand-written program log only
covers 11/11-11/15, so channel identity is unknown for most of this data, and a
grouped split needs *some* group on every segment. Genre is the coarser group,
which makes "hold out a genre" the stricter test: an unseen genre is unseen in
every channel, while an unseen channel may share a genre with training data.
It is stored where the channel used to go (``Segment.channel``,
``LabelFile.channel``, ``SegmentFeatures.channel``) so the grouped splits and
``train.py --holdout`` work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RECORDING_DIR = "recording"
LABELS_DIR = "labels"
#: Audacity's export dialog appends this to the segment stem.
LABEL_TAG = "_labels"


@dataclass(frozen=True)
class LabelEntry:
    stem: str
    genre: str
    path: Path


def is_training_data(root: Path) -> bool:
    root = Path(root)
    return (root / RECORDING_DIR).is_dir() and (root / LABELS_DIR).is_dir()


def recording_dir(root: Path) -> Path:
    return Path(root) / RECORDING_DIR


def label_index(root: Path) -> dict[str, LabelEntry]:
    """``{stem: LabelEntry}`` for every human label file under ``labels/<genre>/``.

    Matches the notebook's rule (a name containing ``_labels``, ``.txt`` or no
    extension), skips this repo's own ``*.proposed.txt`` guesses, and refuses a
    segment labelled in two genres rather than picking one.
    """
    out: dict[str, LabelEntry] = {}
    for path in sorted((Path(root) / LABELS_DIR).glob(f"*/*{LABEL_TAG}*")):
        if not path.is_file() or path.suffix.lower() not in (".txt", ""):
            continue
        if path.name.endswith(".proposed.txt"):
            continue
        stem = path.name.split(LABEL_TAG)[0]
        genre = path.parent.name
        if stem in out:
            raise ValueError(
                f"{stem} is labelled twice: {out[stem].path} and {path}"
            )
        out[stem] = LabelEntry(stem=stem, genre=genre, path=path)
    return out


def genres(root: Path) -> dict[str, str]:
    """``{stem: genre}``: the grouping key for every labelled segment."""
    return {stem: entry.genre for stem, entry in label_index(root).items()}
