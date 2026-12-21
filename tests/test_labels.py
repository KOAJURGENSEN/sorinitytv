"""Audacity label parsing. Rejects anything it would have to guess about."""

from __future__ import annotations

import numpy as np
import pytest

from sorinity.dataset.labels import (
    AD,
    Interval,
    LabelError,
    LabelFile,
    read_audacity,
    read_labels,
    targets,
    write_labels,
)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_region_labels_parse(tmp_path):
    path = _write(tmp_path, "seg.txt", "0.000000\t35.420000\tad\n812.5\t962.0\tad\n")
    label_file = read_audacity(path)
    assert label_file.segment == "seg"
    assert len(label_file.intervals) == 2
    assert label_file.intervals[0].start_s == 0.0
    assert label_file.ad_seconds == pytest.approx(35.42 + 149.5)


def test_untyped_region_is_an_ad(tmp_path):
    """`ad` is the only thing marked, so a blank label means the same."""
    label_file = read_audacity(_write(tmp_path, "seg.txt", "10.0\t40.0\t\n"))
    assert [i.label for i in label_file.intervals] == [AD]


def test_point_label_is_rejected(tmp_path):
    """A point marker has no extent, and inventing one is the quiet corruption
    this parser exists to prevent."""
    path = _write(tmp_path, "seg.txt", "0.0\t30.0\tad\n100.0\t100.0\t1\n")
    with pytest.raises(LabelError, match="point label"):
        read_audacity(path)


def test_overlapping_regions_are_rejected(tmp_path):
    path = _write(tmp_path, "seg.txt", "10.0\t20.0\tad\n15.0\t25.0\tad\n")
    with pytest.raises(LabelError, match="overlap"):
        read_audacity(path)


def test_unknown_label_text_is_rejected(tmp_path):
    path = _write(tmp_path, "seg.txt", "10.0\t20.0\tcommercial\n")
    with pytest.raises(LabelError, match="unknown label"):
        read_audacity(path)


def test_frequency_range_continuation_is_ignored(tmp_path):
    """Audacity appends a '\\low\\thigh' line for labels with a frequency range."""
    path = _write(tmp_path, "seg.txt", "10.0\t20.0\tad\n\\\t100.0\t8000.0\n")
    assert len(read_audacity(path).intervals) == 1


def test_reversed_times_are_normalized(tmp_path):
    label_file = read_audacity(_write(tmp_path, "seg.txt", "40.0\t10.0\tad\n"))
    assert label_file.intervals[0].start_s == 10.0
    assert label_file.intervals[0].end_s == 40.0


def test_targets_label_by_step_centre():
    label_file = LabelFile(segment="s", intervals=[Interval(10.0, 20.0)])
    y, labeled = targets(label_file, n_steps=100, step_s=0.5)
    assert labeled.all(), "no swept region means the whole file was reviewed"
    assert y[:20].sum() == 0
    assert y[20:40].all()
    assert y[40:].sum() == 0


def test_unswept_audio_is_masked_not_called_content():
    """An abandoned hour must not teach the model that adverts are content."""
    label_file = LabelFile(segment="s", intervals=[Interval(0.0, 30.0)], swept=[(0.0, 600.0)])
    y, labeled = targets(label_file, n_steps=7200, step_s=0.5)
    assert labeled[:1200].all()
    assert not labeled[1200:].any()
    assert y[:60].all()


def test_roundtrip_through_jsonl(tmp_path):
    original = {
        "seg": LabelFile(segment="seg", channel="TSN", intervals=[Interval(1.0, 2.0)],
                         swept=[(0.0, 10.0)])
    }
    path = tmp_path / "labels.jsonl"
    write_labels(path, original)
    restored = read_labels(path)
    assert restored["seg"].channel == "TSN"
    assert restored["seg"].swept == [(0.0, 10.0)]
    assert restored["seg"].intervals[0].end_s == 2.0
