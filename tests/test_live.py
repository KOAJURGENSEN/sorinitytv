"""The live detector must make the decision the training report measured.

The central test is end to end: real audio -> the offline extractor + the
training-side matrix -> a forest -> a bundle saved by the same function
``train.py`` uses; then the same audio through :class:`LiveForestDetector` in
awkward chunk sizes. Every step's forest probability and every mute decision
must match. If they ever differ, the offline metrics describe a system that
never runs on the TV.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeClock
from sorinity.audio.segmenter import SegmentWriter
from sorinity.dataset.index import load_segments
from sorinity.features import mfcc as mfcc_mod
from sorinity.features.extract import ExtractConfig, extract_segment
from sorinity.features.stft import FrameSpec, magnitude, mel_filters, window
from sorinity.features.streaming import StreamingExtractor
from sorinity.live.bundle import BundleError, DetectorBundle, save_bundle
from sorinity.live.detector import LiveForestDetector
from sorinity.models import numpy_forest
from sorinity.models.forest import export_forest, fit_forest, rf_matrix
from sorinity.models.fuse import (
    DurationPrior,
    Hysteresis,
    OnlineDecoder,
    Stacker,
    apply_bias,
    decide,
    decode,
    decode_causal,
)

RATE = 32000


# --------------------------------------------------------------- histograms


def _histogram_reference(mfcc_sub, codebook, *, n_steps, frames_per_step, window_steps):
    """The pre-rewrite implementation, kept verbatim as the oracle."""
    k = codebook.shape[0]
    words = mfcc_mod._nearest(mfcc_sub.astype(np.float32), codebook)
    onehot = np.zeros((words.shape[0] + 1, k), dtype=np.float32)
    onehot[np.arange(words.shape[0]) + 1, words] = 1.0
    cumulative = np.cumsum(onehot, axis=0)
    ends = np.clip(((np.arange(n_steps) + 1) * frames_per_step).astype(int), 0, words.shape[0])
    starts = np.clip(ends - int(window_steps * frames_per_step), 0, words.shape[0])
    counts = cumulative[ends] - cumulative[starts]
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)


def test_histogram_matches_the_original_per_frame_version():
    rng = np.random.default_rng(0)
    n_steps, fps = 700, 12.5
    mfcc_sub = rng.standard_normal((int(n_steps * fps), 20)).astype(np.float32)
    codebook = rng.standard_normal((32, 20)).astype(np.float32)
    new = mfcc_mod.histogram(mfcc_sub, codebook, n_steps=n_steps, frames_per_step=fps, window_steps=40)
    old = _histogram_reference(mfcc_sub, codebook, n_steps=n_steps, frames_per_step=fps, window_steps=40)
    np.testing.assert_array_equal(new, old)


def test_streaming_histogram_equals_offline_histogram():
    """Fed exactly the frames the extractor would hand over per step."""
    rng = np.random.default_rng(1)
    spec, sub, n_steps = FrameSpec(), 4, 300
    mfcc_sub = rng.standard_normal((n_steps * spec.frames_per_step // sub, 20)).astype(np.float32)
    codebook = rng.standard_normal((24, 20)).astype(np.float32)
    fps = spec.frames_per_step / sub
    offline = mfcc_mod.histogram(mfcc_sub, codebook, n_steps=n_steps, frames_per_step=fps, window_steps=40)

    live = mfcc_mod.StreamingHistogram(codebook, frames_per_step=fps, window_steps=40)
    rows = []
    for step in range(n_steps):
        g0, g1 = step * spec.frames_per_step, (step + 1) * spec.frames_per_step
        j0, j1 = -(-g0 // sub), -(-g1 // sub)          # subsampled frames on the grid
        rows.append(live.push(mfcc_sub[j0:j1]))
    np.testing.assert_array_equal(np.array(rows), offline)


def test_window_must_be_whole_frames():
    with pytest.raises(ValueError, match="whole frames"):
        mfcc_mod.StreamingHistogram(np.zeros((4, 20)), frames_per_step=12.5, window_steps=3)


def test_codebook_finds_separated_clusters():
    rng = np.random.default_rng(2)
    true = rng.standard_normal((6, 20)).astype(np.float32) * 10
    x = np.concatenate([c + 0.1 * rng.standard_normal((500, 20)) for c in true]).astype(np.float32)
    centres = mfcc_mod.fit_codebook(x, k=6, seed=0)
    nearest = np.linalg.norm(centres[:, None] - true[None], axis=2).min(axis=1)
    assert nearest.max() < 0.1


# ------------------------------------------------------------ streaming MFCC


def test_streaming_mfcc_matches_offline_subsampling():
    spec = FrameSpec()
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(RATE * 20) * 4000).astype(np.int16)
    padded = np.concatenate([np.zeros(spec.overlap, dtype=np.int16), x])
    mag = magnitude(padded, spec, window(spec))
    whole = (mag.shape[0] // spec.frames_per_step) * spec.frames_per_step
    logmel_frames = np.log(mag[:whole].astype(np.float32) ** 2 @ mel_filters(spec, n_mels=64).T + 1e-10)
    offline = (logmel_frames[::4] @ mfcc_mod.dct_matrix(64, 20).T).astype(np.float32)

    extractor = StreamingExtractor(spec)
    live = np.concatenate([s.mfcc_sub for c in range(0, x.size, 7777) for s in extractor.push(x[c:c + 7777])])
    n = min(live.shape[0], offline.shape[0])
    assert n == 500                       # 20 s = 40 steps x 12.5 frames
    np.testing.assert_allclose(live[:n], offline[:n], atol=1e-4)


# ------------------------------------------------------------------ decoder


def test_causal_decoder_never_revises_the_past():
    rng = np.random.default_rng(4)
    p = np.clip(np.repeat(rng.random(40), 25) + 0.1 * rng.standard_normal(1000), 0, 1)
    full = decode_causal(p, DurationPrior())
    half = decode_causal(p[:600], DurationPrior())
    np.testing.assert_array_equal(full[:600], half)


def test_causal_decoder_finds_a_clear_break_and_ends_where_viterbi_does():
    prior = DurationPrior()
    p = np.full(1200, 0.1)
    p[400:800] = 0.9
    causal = decode_causal(p, prior)
    assert causal[:400].sum() == 0
    assert causal[500:800].all()          # it may react late, never not at all
    assert causal[-1] == decode(p, prior)[-1]


def test_online_decoder_ignores_masked_steps():
    d = OnlineDecoder(DurationPrior())
    for _ in range(200):
        d.step(0.05)
    assert all(d.step(0.99, usable=False) == 0 for _ in range(100))


# ------------------------------------------------------------------- forest


def test_numpy_forest_walks_agree_with_sklearn():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((400, 8)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2 > 0.5).astype(int)
    model = fit_forest(x, y, n_estimators=25, min_samples_leaf=3, n_jobs=1)
    bundle = export_forest(model, [f"f{i}" for i in range(8)])
    expected = model.predict_proba(x)[:, 1]
    np.testing.assert_allclose(numpy_forest._predict_joint(bundle, x.astype(np.float64)), expected, atol=1e-9)
    np.testing.assert_allclose(numpy_forest._predict_per_tree(bundle, x.astype(np.float64)), expected, atol=1e-9)
    np.testing.assert_allclose(numpy_forest.predict_proba(bundle, x[7]), expected[7:8], atol=1e-9)


# --------------------------------------------------------------- end to end


def _programme_and_ads(seconds: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Quiet tonal 'programme' with loud, limited broadband 'ad' stretches."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * RATE) / RATE
    is_ad = np.zeros(seconds * 2, dtype=int)            # per 0.5 s step
    for start in (90, 330):
        is_ad[start * 2:(start + 60) * 2] = 1
    ad = np.repeat(is_ad, RATE // 2).astype(bool)
    programme = 0.15 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    commercial = np.clip(0.6 * rng.standard_normal(t.size), -0.5, 0.5)
    audio = np.where(ad, commercial, programme) + 0.01 * rng.standard_normal(t.size)
    return (audio * 30000).astype(np.int16), is_ad


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("live")
    audio, is_ad = _programme_and_ads(480)
    writer = SegmentWriter(tmp / "rec", segment_frames=audio.size, sample_rate=RATE,
                           align_to_hour=False, clock=FakeClock())
    writer.write(audio)
    writer.close()
    (seg,) = load_segments(tmp / "rec")
    # One block, so the offline flux has no block seam (the live stream has none).
    features = extract_segment(seg, ExtractConfig(block_steps=10_000))

    codebook = mfcc_mod.fit_codebook(features.mfcc_sub, k=16, seed=0)
    x, names = rf_matrix(features, codebook)
    y = is_ad[: features.n_steps]
    model = fit_forest(x[features.usable], y[features.usable], feature_names=names,
                       n_estimators=30, min_samples_leaf=5, n_jobs=1)
    stacker = Stacker(branches=("rf",), w=np.array([1.3]), b=-0.2)
    prior = DurationPrior(ad_min_s=10.0, ad_mean_s=60.0, content_min_s=20.0, content_mean_s=180.0)
    hyst = Hysteresis()
    path = tmp / "bundle-rf.npz"
    save_bundle(path, forest=export_forest(model, names), codebook=codebook, stacker=stacker,
                bias=0.25, prior=prior, hysteresis=hyst, sample=features, holdout="synthetic")

    offline_p = numpy_forest.predict_proba(export_forest(model, names), x)
    p_ad = apply_bias(stacker.predict_proba({"rf": offline_p}), 0.25)
    offline_muted = decide(decode_causal(p_ad, prior, mask=features.usable), hyst)
    return audio, path, offline_p, offline_muted, features.usable, y


@pytest.mark.parametrize("chunk", [1000, 16000, 50021])
def test_live_detector_reproduces_the_offline_decision(trained, chunk):
    audio, path, offline_p, offline_muted, usable, _ = trained
    detector = LiveForestDetector(DetectorBundle.load(path))
    out = [d for c in range(0, audio.size, chunk) for d in detector.push(audio[c:c + chunk])]

    n = len(out)
    assert n >= offline_p.size - 1
    np.testing.assert_allclose([d.p_forest for d in out], offline_p[:n], atol=1e-6)
    np.testing.assert_array_equal([d.usable for d in out], usable[:n])
    np.testing.assert_array_equal([d.muted for d in out], offline_muted[:n])


def test_live_detector_actually_mutes_the_ads(trained):
    audio, path, *_, y = trained
    detector = LiveForestDetector(DetectorBundle.load(path))
    muted = np.array([d.muted for d in detector.push(audio)])
    assert muted[y[: muted.size] == 1].mean() > 0.7
    assert muted[y[: muted.size] == 0].mean() < 0.05


def test_fabricated_audio_is_masked_not_believed(trained):
    audio, path, *_ = trained
    detector = LiveForestDetector(DetectorBundle.load(path))
    detector.push(audio[: RATE * 60])
    out = detector.push(np.zeros(RATE * 3, dtype=np.int16), fabricated=True)
    out += detector.push(audio[RATE * 63: RATE * 70])
    masked = [d.end_s for d in out if not d.usable]
    assert masked and min(masked) <= 60.5 and max(masked) >= 63.5


def test_old_bundle_without_codebook_is_refused(tmp_path, trained):
    import json

    _, path, *_ = trained
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files if k not in ("codebook", "meta")}
        meta = json.loads(str(data["meta"]))
    meta.pop("bundle_version")
    old = tmp_path / "old.npz"
    np.savez(old, **arrays, meta=json.dumps(meta))
    with pytest.raises(BundleError, match="predates live support"):
        DetectorBundle.load(old)


# ------------------------------------------------------------- TV mute wiring


class _FakeWebOs:
    """Behaves like aiowebostv 1.0: refuses to be built outside a running loop."""

    instances: list = []

    def __init__(self, host, client_key=None):
        import asyncio

        asyncio.get_running_loop()          # what the real client does; raises off-loop
        self.host, self.client_key, self.calls = host, client_key or "issued-key", []
        _FakeWebOs.instances.append(self)

    async def connect(self):
        self.calls.append("connect")

    def is_connected(self):
        return True

    async def set_mute(self, muted):
        self.calls.append(("mute", muted))

    async def disconnect(self):
        self.calls.append("disconnect")


def test_tv_mute_builds_the_client_on_its_loop_and_saves_a_new_key(monkeypatch):
    import time as _time

    import aiowebostv
    from sorinity.live import __main__ as live_main

    saved = []
    monkeypatch.setattr(aiowebostv, "WebOsClient", _FakeWebOs)
    monkeypatch.setattr(live_main, "save_key", lambda k: saved.append(k) or "/x/.env")
    _FakeWebOs.instances.clear()

    mute = live_main.TvMute("10.0.0.114", None)       # no key yet: first pairing
    assert saved == ["issued-key"]
    mute.set(True)
    for _ in range(100):
        if ("mute", True) in _FakeWebOs.instances[0].calls:
            break
        _time.sleep(0.01)
    mute.close()
    assert _FakeWebOs.instances[0].calls[:2] == ["connect", ("mute", True)]
    assert ("mute", False) in _FakeWebOs.instances[0].calls   # never left muted on exit

    live_main.TvMute("10.0.0.114", "known-key").close()      # a saved key is not re-saved
    assert saved == ["issued-key"]
