"""The mn10 + GRU branch, live: one ad probability per 0.5 s step.

Mirrors ``notebooks/sorinity_mn10_gru.ipynb`` exactly, without torch:

* **Mel front end** -- a numpy port of the notebook's ``MelFrontEnd`` (EfficientAT's
  evaluation path): pre-emphasis ``y[n] = x[n+1] - 0.97 x[n]``, a centred
  1024-point STFT with an 800-sample symmetric Hann window and hop 320 (reflect
  padding), 128 Kaldi mel bands 0-15 kHz, then ``(log(p + 1e-5) + 4.5) / 5``.
* **Trunk** -- ``mn10_trunk.onnx``: the 2 s window's mel in, one embedding out.
  Embeddings are rounded through float16, as the notebook caches them.
* **GRU** -- ``ad_gru.onnx`` over the last 60 embeddings (fewer at the start);
  the last logit is step ``k``'s.

Step ``k`` is the 2 s of audio ending at ``(k + 1) * 0.5`` s, zeros before the
stream starts -- the notebook's grid, and the forest's.

``onnxruntime`` is imported lazily, so the rest of the package (and the test
suite) runs without it: ``pip install -e '.[gru]'``.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

MANIFEST = "gru_manifest.json"


class GruError(ValueError):
    """The GRU export is missing, altered, or not what this code expects."""


def kaldi_mel_banks(n_mels: int, n_fft: int, sr: int, fmin: float, fmax: float) -> np.ndarray:
    """``(n_mels, n_fft // 2 + 1)``: the notebook's ``kaldi_mel_banks``, in numpy."""
    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    lo, hi = mel(float(fmin)), mel(float(fmax))
    delta = (hi - lo) / (n_mels + 1)
    b = np.arange(n_mels, dtype=np.float64)[:, None]
    left, centre, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
    m = mel((sr / n_fft) * np.arange(n_fft // 2, dtype=np.float64))[None, :]
    bins = np.clip(np.minimum((m - left) / (centre - left), (right - m) / (right - centre)), 0.0, None)
    return np.pad(bins, ((0, 0), (0, 1))).astype(np.float32)   # zero Nyquist column


class MelFrontEnd:
    """``(samples,)`` float32 in [-1, 1) -> ``(n_mels, frames)`` float32."""

    def __init__(self, *, sample_rate: int = 32000, n_fft: int = 1024, win: int = 800,
                 hop: int = 320, n_mels: int = 128, fmin: float = 0.0, fmax: float = 15000.0,
                 preemphasis: float = 0.97) -> None:
        self.n_fft, self.hop, self.preemphasis = n_fft, hop, preemphasis
        window = np.hanning(win)                                  # == hann_window(periodic=False)
        left = (n_fft - win) // 2                                  # torch centres a short window
        self.window = np.zeros(n_fft)
        self.window[left:left + win] = window
        self.basis = kaldi_mel_banks(n_mels, n_fft, sample_rate, fmin, fmax).astype(np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = x[1:] - self.preemphasis * x[:-1]                      # conv1d([-0.97, 1]), no padding
        pad = self.n_fft // 2
        y = np.pad(y, (pad, pad), mode="reflect")                  # torch.stft(center=True)
        n_frames = 1 + (y.shape[0] - self.n_fft) // self.hop
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(n_frames, self.n_fft), strides=(y.strides[0] * self.hop, y.strides[0]),
            writeable=False,
        )
        spec = np.fft.rfft(frames * self.window, axis=1)
        power = spec.real ** 2 + spec.imag ** 2                    # (frames, bins)
        mel = self.basis @ power.T                                 # (n_mels, frames)
        return ((np.log(mel + 1e-5) + 4.5) / 5.0).astype(np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GruBranch:
    """Feed 32 kHz int16; get ``(step, P(ad))`` for every completed step."""

    def __init__(self, trunk, gru, manifest: dict) -> None:
        self.manifest = manifest
        self.run_id = str(manifest["run_id"])
        self.sample_rate = int(manifest["sample_rate"])
        self.hop = int(round(manifest["hop_s"] * self.sample_rate))
        self.win = int(round(manifest["win_s"] * self.sample_rate))
        self.context = int(manifest["context"])
        self.mel = MelFrontEnd(sample_rate=self.sample_rate, **manifest["mel"])
        self._trunk, self._gru = trunk, gru
        self._trunk_in = trunk.get_inputs()[0].name
        self._gru_in = gru.get_inputs()[0].name
        self.reset()

    @classmethod
    def load(cls, directory: Path) -> "GruBranch":
        directory = Path(directory)
        try:
            manifest = json.loads((directory / MANIFEST).read_text())
        except FileNotFoundError as exc:
            raise GruError(f"{directory}: no {MANIFEST}; export it with the current notebook") from exc
        paths = {}
        for role in ("trunk", "gru"):
            entry = manifest["files"][role]
            path = directory / entry["name"]
            if not path.exists():
                raise GruError(f"{path} is missing")
            if _sha256(path) != entry["sha256"]:
                raise GruError(f"{path} does not match the manifest (run {manifest['run_id']})")
            paths[role] = path
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise GruError("the GRU branch needs onnxruntime: pip install -e '.[gru]'") from exc
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in wanted if p in ort.get_available_providers()]
        trunk = ort.InferenceSession(str(paths["trunk"]), providers=providers)
        gru = ort.InferenceSession(str(paths["gru"]), providers=providers)
        return cls(trunk, gru, manifest)

    def reset(self) -> None:
        """Forget the past: zeros before the next sample, as at a file start offline."""
        self._audio = np.zeros(self.win, dtype=np.float32)   # the last WIN samples
        self._fill = 0                                        # samples since the last step
        self._step = 0
        self._embeddings: deque[np.ndarray] = deque(maxlen=self.context)

    def embed(self, window: np.ndarray) -> np.ndarray:
        mel = self.mel(window)[None, None]                    # (1, 1, n_mels, frames)
        emb = self._trunk.run(None, {self._trunk_in: mel})[0][0]
        return emb.astype(np.float16).astype(np.float32)      # as the notebook caches it

    def push(self, samples: np.ndarray) -> list[tuple[int, float]]:
        x = np.asarray(samples, dtype=np.int16).astype(np.float32) / 32768.0
        out: list[tuple[int, float]] = []
        while x.size:
            take = min(self.hop - self._fill, x.size)
            self._audio = np.concatenate([self._audio[take:], x[:take]])
            self._fill += take
            x = x[take:]
            if self._fill == self.hop:
                self._fill = 0
                self._embeddings.append(self.embed(self._audio))
                seq = np.stack(self._embeddings)[None]        # (1, <=60, D)
                logit = float(self._gru.run(None, {self._gru_in: seq})[0][0, -1])
                out.append((self._step, float(1.0 / (1.0 + np.exp(-logit)))))
                self._step += 1
        return out
