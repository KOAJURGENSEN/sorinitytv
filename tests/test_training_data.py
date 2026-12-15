"""``training_data/``: FLAC segments decoded at read time, grouped by genre.

The property that matters: a segment read from FLAC is indistinguishable from
the WAV the recorder wrote -- same samples, same features, same masks -- so
compressing the corpus changes nothing downstream.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from conftest import FakeClock
from sorinity.audio.segmenter import SegmentWriter
from sorinity.dataset import training_data
from sorinity.dataset.index import load_segments
from sorinity.dataset.labels import LabelError, read_audacity
from sorinity.features.extract import ExtractConfig, SegmentFeatures, extract_directory

RATE = 32000
SEG_FRAMES = RATE * 6


def _noise(n: int, seed: int) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(n) * 3000).astype(np.int16)


def _record(directory, seconds: float) -> None:
    writer = SegmentWriter(
        directory, segment_frames=SEG_FRAMES, sample_rate=RATE, align_to_hour=False,
        clock=FakeClock(),
    )
    writer.write(_noise(int(seconds * RATE), seed=1))
    writer.close()


def _to_flac(src, dst) -> None:
    """What building training_data/recording/ does: FLAC the audio, copy the card."""
    dst.mkdir(parents=True, exist_ok=True)
    for wav in sorted(src.glob("*.wav")):
        data, rate = sf.read(wav, dtype="int16")
        sf.write(dst / f"{wav.stem}.flac", data, rate, subtype="PCM_16")
        (dst / f"{wav.stem}.json").write_text(wav.with_suffix(".json").read_text())


def test_flac_decodes_to_the_recorded_samples(tmp_path):
    _record(tmp_path / "raw", seconds=12)
    _to_flac(tmp_path / "raw", tmp_path / "flac")

    wavs = load_segments(tmp_path / "raw")
    flacs = load_segments(tmp_path / "flac")
    assert [s.stem for s in flacs] == [s.stem for s in wavs] and len(flacs) == 2
    for w, f in zip(wavs, flacs):
        assert f.audio.suffix == ".flac"
        assert f.frames == w.frames
        np.testing.assert_array_equal(f.read(), w.read())


def test_features_from_flac_match_features_from_wav(tmp_path):
    _record(tmp_path / "raw", seconds=12)
    _to_flac(tmp_path / "raw", tmp_path / "flac")
    cfg = ExtractConfig()

    from_wav = extract_directory(tmp_path / "raw", tmp_path / "fw", cfg)
    from_flac = extract_directory(tmp_path / "flac", tmp_path / "ff", cfg)
    assert [p.name for p in from_wav] == [p.name for p in from_flac]
    for a, b in zip(from_wav, from_flac):
        fa, fb = SegmentFeatures.load(a), SegmentFeatures.load(b)
        np.testing.assert_array_equal(fa.logmel, fb.logmel)
        np.testing.assert_array_equal(fa.hand, fb.hand)
        np.testing.assert_array_equal(fa.usable, fb.usable)


def test_a_stem_stored_as_both_wav_and_flac_is_refused(tmp_path):
    _record(tmp_path, seconds=5)
    wav = next(tmp_path.glob("*.wav"))
    data, rate = sf.read(wav, dtype="int16")
    sf.write(wav.with_suffix(".flac"), data, rate)
    with pytest.raises(ValueError, match="both .wav and .flac"):
        load_segments(tmp_path)


def _mark_incomplete(card_path, frames=None) -> None:
    card = json.loads(card_path.read_text())
    card["complete"] = False
    if frames is not None:
        card["frames"] = frames
    card_path.write_text(json.dumps(card))


def test_incomplete_card_is_accepted_only_when_it_matches_the_audio(tmp_path):
    """A recorder stopped mid-hour leaves a short segment whose card says
    ``complete: false`` but whose ``frames`` is exactly what is on disk."""
    _record(tmp_path, seconds=5)
    card_path = next(tmp_path.glob("*.json"))
    _mark_incomplete(card_path)
    assert len(load_segments(tmp_path)) == 1

    _mark_incomplete(card_path, frames=1)     # card disagrees with the audio
    assert load_segments(tmp_path) == []


def _layout(tmp_path, labels: dict[str, str]):
    root = tmp_path / "training_data"
    _record(tmp_path / "raw", seconds=12)
    _to_flac(tmp_path / "raw", root / "recording")
    stems = sorted(p.stem for p in (root / "recording").glob("*.flac"))
    for stem, genre in zip(stems, labels):
        folder = root / "labels" / genre
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stem}_labels.txt").write_text(labels[genre])
    return root, stems


def test_label_index_groups_by_genre_folder(tmp_path):
    root, stems = _layout(tmp_path, {"news": "1.0\t2.0\tad\n", "sports": ""})
    (root / "labels" / "news" / f"{stems[0]}.proposed.txt").write_text("0\t1\tad\n")

    assert training_data.is_training_data(root)
    assert training_data.genres(root) == {stems[0]: "news", stems[1]: "sports"}

    written = extract_directory(
        training_data.recording_dir(root), tmp_path / "features", ExtractConfig(),
        groups=training_data.genres(root),
    )
    assert {SegmentFeatures.load(p).channel for p in written} == {"news", "sports"}


def test_a_segment_labelled_in_two_genres_is_refused(tmp_path):
    root, stems = _layout(tmp_path, {"news": "", "sports": ""})
    (root / "labels" / "sports" / f"{stems[0]}_labels.txt").write_text("")
    with pytest.raises(ValueError, match="labelled twice"):
        training_data.label_index(root)


def test_point_labels_are_skipped_only_when_asked(tmp_path):
    path = tmp_path / "seg_labels.txt"
    path.write_text("10.0\t40.0\tad\n55.5\t55.5\t\n")
    with pytest.raises(LabelError, match="point label"):
        read_audacity(path)

    label_file = read_audacity(path, ignore_points=True)
    assert [(i.start_s, i.end_s) for i in label_file.intervals] == [(10.0, 40.0)]
    assert label_file.ignored_points == [2]
