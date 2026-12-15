"""Stacking the mn10 GRU with the forest: offline fit, live pairing, export parity.

The parity test at the bottom needs the real export (``gru/latest`` from the HF
dataset) and onnxruntime; it is skipped without them, so this file runs on a
machine with neither torch nor onnxruntime.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeClock
from sorinity.audio.segmenter import SegmentWriter
from sorinity.dataset.index import load_segments
from sorinity.features import mfcc as mfcc_mod
from sorinity.features.extract import ExtractConfig, extract_segment
from sorinity.live.bundle import BundleError, DetectorBundle, rebundle, save_bundle
from sorinity.live.detector import LiveForestDetector
from sorinity.live.gru import MelFrontEnd, kaldi_mel_banks
from sorinity.models import numpy_forest
from sorinity.models.forest import export_forest, fit_forest, rf_matrix
from sorinity.models.fuse import DurationPrior, Hysteresis, Stacker, apply_bias
from sorinity.ensemble import ForestOof, OofSegment, combine, file_sha256, fit_ensemble
from sorinity.models.gru_oof import GruOof, GruOofError

RATE = 32000
ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _oof_file(path, predictions, **meta):
    base = {"run_id": "run-1", "fold_by": "genre", "hop_s": 0.5, "logo_steps": 10000}
    base.update(meta)
    np.savez(path, meta=json.dumps(base), **predictions)
    return path


# ------------------------------------------------------------------ gru_oof


def test_alignment_allows_one_step_of_rounding_and_no_more(tmp_path):
    oof = GruOof.load(_oof_file(tmp_path / "g.npz", {"a": np.full(100, 0.3), "b": np.full(97, 0.3)}))
    aligned = oof.aligned("a", 101)
    assert aligned.shape == (101,) and np.isnan(aligned[-1]) and np.all(aligned[:100] == 0.3)
    assert oof.aligned("a", 99).shape == (99,)
    assert oof.aligned("missing", 100) is None
    with pytest.raises(GruOofError, match="not the same grid"):
        oof.aligned("b", 100)


@pytest.mark.parametrize("meta, match", [
    ({"fold_by": "random"}, "not 'genre'"),
    ({"run_id": ""}, "no run_id"),
    ({"hop_s": 1.0}, "GRU hop"),
])
def test_bad_exports_are_refused(tmp_path, meta, match):
    path = _oof_file(tmp_path / "g.npz", {"a": np.zeros(10)}, **meta)
    with pytest.raises(GruOofError, match=match):
        GruOof.load(path, step_s=0.5)


# ------------------------------------------------------------- the ensemble


def _forest_oof(rng, *, holdout=None):
    """Six hours in three genres; the GRU is informative, the forest mostly noise."""
    segments, preds = [], {}
    for i in range(6):
        y = (np.arange(2000) // 250 % 2).astype(np.int8)
        genre = f"g{i % 3}"
        role = "held" if genre == holdout else "oof"
        rf = np.clip(0.5 + 0.05 * y + 0.2 * rng.standard_normal(2000), 0.01, 0.99)
        segments.append(OofSegment(f"s{i}", genre, role, rf, y, np.ones(2000, dtype=bool)))
        preds[f"s{i}"] = np.clip(0.15 + 0.7 * y + 0.1 * rng.standard_normal(2000), 0.01, 0.99)
    meta = {"holdout": holdout, "step_s": 0.5, "prior": DurationPrior().__dict__,
            "hysteresis": Hysteresis().__dict__, "budget_s": 10.0}
    return ForestOof(segments, meta), preds


def test_forest_oof_round_trips(tmp_path):
    forest, _ = _forest_oof(np.random.default_rng(0), holdout="g2")
    forest.save(tmp_path / "oof-rf.npz")
    back = ForestOof.load(tmp_path / "oof-rf.npz")
    assert back.holdout == "g2" and [s.role for s in back.segments] == [s.role for s in forest.segments]
    for a, b in zip(forest.segments, back.segments):
        assert a.stem == b.stem and a.genre == b.genre
        np.testing.assert_allclose(a.p, b.p, atol=1e-7)
        assert (a.y == b.y).all() and (a.mask == b.mask).all()


def test_combine_pairs_by_step_masks_the_gap_and_drops_unscored_hours(tmp_path):
    forest, preds = _forest_oof(np.random.default_rng(0))
    preds["s0"] = preds["s0"][:-1]                 # one step short: rounding, kept and masked
    del preds["s5"]                                # never scored by the GRU: dropped
    rows = combine(forest, GruOof.load(_oof_file(tmp_path / "g.npz", preds)), "oof")
    assert rows.stems == ["s0", "s1", "s2", "s3", "s4"] and rows.dropped == ["s5"]
    assert not rows.mask[1999] and rows.mask[:1999].all() and rows.mask[2000:].all()
    assert np.isfinite(rows.inputs["gru"]).all() and len(rows) == 5 * 2000


def test_ensemble_weights_the_informative_model_and_never_fits_on_the_holdout(tmp_path):
    forest, preds = _forest_oof(np.random.default_rng(1), holdout="g2")
    result = fit_ensemble(forest, GruOof.load(_oof_file(tmp_path / "g.npz", preds)))
    w = dict(zip(result.stacker.branches, result.stacker.w))
    assert w["gru"] > 3 * abs(w["rf"])
    assert result.pr_auc_combined >= result.pr_auc_alone["rf"]
    assert {s for s in result.oof_rows.stems} == {"s0", "s1", "s3", "s4"}
    assert result.held_rows.stems == ["s2", "s5"] and result.held_table is not None


def test_ensemble_script_writes_a_bundle_for_the_live_detector(stacked, tmp_path):
    *_, forest_bundle = stacked
    run = tmp_path / "run"
    run.mkdir()
    (run / "bundle-rf.npz").write_bytes(forest_bundle.read_bytes())
    forest, preds = _forest_oof(np.random.default_rng(2))
    forest.meta["forest_sha256"] = file_sha256(run / "bundle-rf.npz")
    forest.save(run / "oof-rf.npz")
    gru = _oof_file(tmp_path / "g.npz", preds)

    assert _script("ensemble").main([str(run), "--gru-oof", str(gru)]) == 0
    bundle = DetectorBundle.load(run / "ensemble" / "bundle-ensemble.npz")
    assert bundle.needs_gru and bundle.gru_run_id == "run-1"
    original = DetectorBundle.load(run / "bundle-rf.npz")
    assert bundle.feature_names == original.feature_names
    np.testing.assert_array_equal(bundle.codebook, original.codebook)

    forest.meta["forest_sha256"] = "0" * 64          # OOF from some other forest run
    forest.save(run / "oof-rf.npz")
    with pytest.raises(BundleError, match="not the forest"):
        _script("ensemble").main([str(run), "--gru-oof", str(gru)])


def test_prior_overrides_are_tuned_with_and_shipped_in_the_bundle(stacked, tmp_path):
    """The bias is tuned under one prior; the live decoder must run that same prior."""
    *_, forest_bundle = stacked
    run = tmp_path / "run"
    run.mkdir()
    (run / "bundle-rf.npz").write_bytes(forest_bundle.read_bytes())
    forest, preds = _forest_oof(np.random.default_rng(2))
    forest.meta["prior"] = DurationPrior(ad_min_s=61.5, ad_mean_s=159.0).__dict__
    forest.meta["forest_sha256"] = file_sha256(run / "bundle-rf.npz")
    forest.save(run / "oof-rf.npz")
    gru = _oof_file(tmp_path / "g.npz", preds)

    assert _script("ensemble").main([str(run), "--gru-oof", str(gru), "--ad-min-s", "20",
                                     "--content-min-s", "45"]) == 0
    shipped = DetectorBundle.load(run / "ensemble" / "bundle-ensemble.npz").prior
    # only the two minimums changed; the means stay as measured
    assert shipped == DurationPrior(ad_min_s=20.0, ad_mean_s=159.0, content_min_s=45.0)
    report = json.loads((run / "ensemble" / "ensemble_report.json").read_text())
    assert report["prior"]["ad_min_s"] == 20.0 and report["prior"]["content_min_s"] == 45.0

    # Without the flag the forest run's measured prior is what ships.
    assert _script("ensemble").main([str(run), "--gru-oof", str(gru), "--out", str(tmp_path / "d")]) == 0
    assert DetectorBundle.load(tmp_path / "d" / "bundle-ensemble.npz").prior.ad_min_s == 61.5

    for flag in ("--ad-min-s", "--content-min-s"):
        assert _script("ensemble").main([str(run), "--gru-oof", str(gru), flag, "0.5"]) == 2


# ------------------------------------------------------- live pairing (stub)


class StubGru:
    """Stands in for GruBranch: emits a fixed probability per 0.5 s step."""

    def __init__(self, probs, run_id="run-1"):
        self.probs, self.run_id = probs, run_id
        self.reset()

    def reset(self):
        self._samples, self._step = 0, 0

    def push(self, samples):
        self._samples += len(samples)
        out = []
        while (self._step + 1) * RATE // 2 <= self._samples:
            out.append((self._step, float(self.probs[self._step])))
            self._step += 1
        return out


@pytest.fixture(scope="module")
def stacked(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gru")
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(RATE * 150) * 3000).astype(np.int16)
    writer = SegmentWriter(tmp / "rec", segment_frames=audio.size, sample_rate=RATE,
                           align_to_hour=False, clock=FakeClock())
    writer.write(audio)
    writer.close()
    (seg,) = load_segments(tmp / "rec")
    features = extract_segment(seg, ExtractConfig(block_steps=10_000))
    codebook = mfcc_mod.fit_codebook(features.mfcc_sub, k=8, seed=0)
    x, names = rf_matrix(features, codebook)
    y = (np.arange(features.n_steps) // 60 % 2).astype(int)
    model = fit_forest(x, y, feature_names=names, n_estimators=10, min_samples_leaf=5, n_jobs=1)
    forest = export_forest(model, names)

    gru_probs = np.clip(0.2 + 0.6 * y + 0.05 * rng.standard_normal(y.size), 0.01, 0.99)
    # What train.py writes (the forest alone), then what ensemble.py makes of it.
    forest_path = tmp / "bundle-rf.npz"
    save_bundle(forest_path, forest=forest, codebook=codebook,
                stacker=Stacker(branches=("rf",), w=np.array([1.0])), bias=0.0,
                prior=DurationPrior(), hysteresis=Hysteresis(), sample=features)
    stacker = Stacker(branches=("gru", "rf"), w=np.array([1.5, 0.4]), b=-0.3)
    path = tmp / "bundle-ensemble.npz"
    rebundle(forest_path, path, stacker=stacker, bias=0.1, gru_run_id="run-1")
    p_rf = numpy_forest.predict_proba(forest, x)
    expected = apply_bias(stacker.predict_proba({"rf": p_rf, "gru": gru_probs}), 0.1)
    return audio, path, gru_probs, expected, forest_path


@pytest.mark.parametrize("chunk", [700, 16000, 33333])
def test_live_pairs_the_gru_with_the_forest_step_for_step(stacked, chunk):
    audio, path, gru_probs, expected, _ = stacked
    detector = LiveForestDetector(DetectorBundle.load(path), gru=StubGru(gru_probs))
    out = [d for c in range(0, audio.size, chunk) for d in detector.push(audio[c:c + chunk])]
    assert len(out) >= expected.size - 1
    np.testing.assert_allclose([d.p_gru for d in out], gru_probs[:len(out)])
    np.testing.assert_allclose([d.p_ad for d in out], expected[:len(out)], atol=1e-9)


def test_a_bundle_that_stacks_the_gru_refuses_to_run_without_the_right_one(stacked):
    _, path, gru_probs, _, _ = stacked
    bundle = DetectorBundle.load(path)
    with pytest.raises(BundleError, match="pass --gru"):
        LiveForestDetector(bundle)
    with pytest.raises(BundleError, match="not the one"):
        LiveForestDetector(bundle, gru=StubGru(gru_probs, run_id="other-run"))


def test_rebundle_needs_a_run_id_for_a_gru_stacker(stacked, tmp_path):
    *_, forest_path = stacked
    with pytest.raises(BundleError, match="run id"):
        rebundle(forest_path, tmp_path / "x.npz", stacker=Stacker(("gru", "rf"), np.ones(2)),
                 bias=0.0, gru_run_id=None)
    assert not DetectorBundle.load(forest_path).needs_gru      # the forest bundle runs alone


# ----------------------------------------------------------- mel front end


def test_mel_front_end_shape_and_banks():
    # 2 s -> 200 frames: pre-emphasis drops a sample, then a centred hop-320 STFT.
    mel = MelFrontEnd()(np.zeros(2 * RATE, dtype=np.float32))
    assert mel.shape == (128, 200)
    banks = kaldi_mel_banks(128, 1024, RATE, 0.0, 15000.0)
    assert banks.shape == (128, 513) and (banks >= 0).all() and banks[:, -1].sum() == 0
    assert (banks.sum(axis=1) > 0).all()


# ---------------------------------------------------------- export parity

PARITY_DIR = Path(os.environ.get("SORINITY_GRU_DIR", ROOT / "hf" / "gru" / "latest"))


@pytest.mark.skipif(not (PARITY_DIR / "gru_parity.npz").exists(), reason="no GRU export here")
def test_live_gru_reproduces_the_notebook():
    pytest.importorskip("onnxruntime")
    from sorinity.live.gru import GruBranch

    branch = GruBranch.load(PARITY_DIR)
    with np.load(PARITY_DIR / "gru_parity.npz") as fx:
        audio, mel0, p_offline = fx["audio"], fx["mel_first_window"], fx["p_offline"]
    first = np.concatenate([np.zeros(branch.win - branch.hop, np.float32),
                            audio[: branch.hop].astype(np.float32) / 32768.0])
    np.testing.assert_allclose(branch.mel(first), mel0, atol=1e-4)
    p_live = np.array([p for c in range(0, audio.size, 4096) for _, p in branch.push(audio[c:c + 4096])])
    n = min(p_live.size, p_offline.size)
    # The notebook embeds with fp16 autocast on the GPU; the ONNX trunk is fp32.
    assert n > 100 and np.abs(p_live[:n] - p_offline[:n]).max() < 0.03
