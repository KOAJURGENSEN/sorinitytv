# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Sorinity is a commercial squasher for live TV. An HDMI 2.0 audio extractor taps the TV
feed and emits analog L/R; a USB capture device digitizes it for a Jetson Orin Nano 8GB,
which runs continuous inference — an EfficientAT head generating features, a GRU
classifying time-series audio windows, plus audio fingerprinting to match known ads. A
detection mutes the TV over webOS.

What exists and runs in production on the Jetson: the recorder (training data), the
forest + mn10/GRU ensemble detector (`sorinity.live`) and the webOS mute. Audio
fingerprinting is not written yet (`fuse.decide(gate=...)` is its hook).

## Commands

```bash
# Setup (libportaudio2 is a hard requirement of sounddevice on Linux)
sudo apt install -y libportaudio2
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,tv]'

.venv/bin/python -m pytest                        # whole suite, needs no audio hardware
.venv/bin/python -m pytest tests/test_segmenter.py -q
.venv/bin/python -m pytest tests/test_capture_clock.py::test_clock_drift_alone_never_pads

# Which input to record from — always pick a "(hw:...)" entry
.venv/bin/python -m sorinity.recorder --list-devices

# Record (production shape)
.venv/bin/python -m sorinity.recorder --device "USB PnP" --out raw_recordings

# Short run against any input, for checking a change by ear
.venv/bin/python -m sorinity.recorder --device 0 --segment-seconds 10 --max-seconds 35 --out /tmp/smoke

# No hardware at all
.venv/bin/python -m sorinity.recorder --synthetic --segment-seconds 2 --max-seconds 7 --out /tmp/syn

# Fix a .wav.part left by a power cut (the recorder also does this at startup)
scripts/repair_wav.py --all raw_recordings/

# Train the forest detector from training_data/ (recording/*.flac + labels/<genre>/)
# FLACs are decoded on the fly; the genre folder is the group --holdout names
# Each job peaks ~2.2 GB: on this 14 GB laptop keep --jobs <= 3 (10 OOM-killed the desktop)
scripts/features.py training_data work/features --jobs 3
scripts/ingest_labels.py training_data labels/labels.jsonl
scripts/train.py --holdout sports                 # -> work/models/bundle-rf.npz
scripts/pack_forest_inputs.py --push              # refresh the Colab notebook's inputs

# Run the forest detector live (every 0.5 s). Replay a file first; --mute is opt-in
.venv/bin/python -m sorinity.live --file training_data/recording/<hour>.flac
.venv/bin/python -m sorinity.live --device "USB PnP"
.venv/bin/python -m sorinity.live --device "USB PnP" --mute 10.0.0.114   # key from .env

# Forest + mn10 GRU stacked (3rd stage; notebooks/sorinity_ensemble.ipynb on Colab)
scripts/train.py --holdout none --out work/models          # also writes oof-rf.npz
scripts/ensemble.py work/models --gru-oof hf/gru/latest/gru_oof.npz
# Operating point without retraining: --budget (false-mute s/content-h), and the
# decoder's duration floors --ad-min-s / --content-min-s (production: 61.5 / 20, budget 200)
.venv/bin/python -m sorinity.live --bundle work/models/ensemble/bundle-ensemble.npz \
    --gru hf/gru/latest --device "USB PnP"                  # needs '.[gru]' (Jetson: onnxruntime-gpu)

# Verify the far end of the pipeline (pairs on first run; key saved to .env)
scripts/webos_mute_probe.py 10.0.0.114
```

## The three invariants

Everything in `src/sorinity/audio/` exists to protect these. Breaking one corrupts the
dataset silently — nothing crashes, the features just quietly get worse.

### 1. 32 kHz, never 48 kHz

EfficientAT was trained at 32 kHz. `config.SAMPLE_RATE` is the only place the rate is
written down. We reach it one of two ways, decided in `devices.choose_capture_rate`:

- A direct ALSA `hw:` device that genuinely opens at 32 kHz → capture natively, no
  resampling, output is bit-identical to the device.
- Anything else → capture at the device's real rate and resample explicitly with
  `soxr.ResampleStream` (`audio/resample.py`).

**Never capture through a sound server** (`pipewire`, `pulse`, `default`, `sysdefault`,
`dmix`). It resamples invisibly, and it will happily *accept* a 32 kHz request while
converting underneath — so a support check against it is worse than useless, it's a lie.
`resolve_device(prefer_hw=True)` prefers `(hw:...)` entries and warns loudly otherwise.

### 2. Two clocks, two jobs

The device sample clock and the NTP wall clock are different clocks that drift apart. A
USB capture crystal is off nominal by tens to hundreds of ppm — ~0.36 s per hour at
100 ppm, ~8.6 s per day. Conflating them is the easiest way to ruin this data.

- **The frame ledger (device clock) decides where segment boundaries fall.** Every
  completed segment holds exactly 3600 s *of samples*.
- **The wall clock names the files.** Names must match broadcast schedules, which follow
  NTP, not the capture crystal.
- **Never pad or drop samples to reconcile the two.** Padding happens only for losses
  something actually reported — see below. Drift is *measured and reported*
  (`measured_input_rate_hz`, `drift_ppm` in every sidecar), never corrected for.
  `tests/test_capture_clock.py::test_clock_drift_alone_never_pads` locks this down.

### 3. Gapless, sample-exact, honestly labelled

One capture stream is opened once and never reopened per segment; reopening costs
tens to hundreds of ms and is exactly how gaps appear. A block straddling a segment
boundary is **split**, never rounded, delayed, or dropped (`segmenter.SegmentWriter.write`).
The test that matters: concatenating every file reproduces the input sample for sample.

Fabricated silence is only ever written for a *known* loss, and always recorded:

| reason | how the extent is known |
| --- | --- |
| `input_overflow` | gap between consecutive callbacks' `inputBufferAdcTime` — that *is* the device clock |
| `input_overflow_unmeasured` | backend gave no usable ADC timestamps: recorded with `frames: 0`, nothing padded |
| `queue_overrun` | our consumer fell behind; we know exactly what we discarded |
| `reconnect` | device vanished. No device clock while it's gone, so the outage is measured on the wall clock — the one legitimate exception |

An outage longer than `DEFAULT_MAX_PAD_SECONDS` (60 s) is **not** padded: hours of
fabricated silence is worse than an honest break, so the capture layer emits a
`DISCONTINUITY` and the writer calls `break_continuity()`.

## Never hardcode a capture blocksize

`DEFAULT_BLOCKSIZE = 0` means "let PortAudio pick a size the device can sustain",
and it should stay that way. A blocksize at or above the device's maximum ALSA
`PERIOD_SIZE` leaves no room to double-buffer and the stream xruns on nearly every
callback — while *looking* like it works, because the loss accounting dutifully
pads the gaps and you get a recording that is mostly fabricated silence.

Measured here on `sof-hda-dsp` (max period 4096, max buffer 16384):

| blocksize | latency | overflows | frames delivered |
| --- | --- | --- | --- |
| 4096 | high | 19 of 20 callbacks | 33% |
| 2048 | high | 0 | 100% |
| 1024 | high | 0 | 100% |
| 0 | high | 0 | 100% |

`arecord` on the same device was clean throughout, which is the quick way to tell a
capture-settings problem from a hardware one. Check `arecord -D hw:X,Y --dump-hw-params`
for the device's real limits. `ContinuousCapture` logs an error when more than 1% of a
stream is fabricated, so this failure mode is loud rather than silent.

## Data contract for downstream stages

`raw_recordings/` holds `YYYY-MM-DD_HH-MM-SS.wav` (local 24h, mono 16-bit PCM @ 32 kHz,
230 MB/hr, 5.5 GB/day) beside a `.json` sidecar per segment.

- **A `.wav` without a `.part` suffix is complete and has its sidecar.** In-progress audio
  is `NAME.wav.part`; the sidecar is written at open and refreshed on flush, so a crashed
  segment keeps its provenance and only needs its length repaired.
- **Mask every padded region before training.** Silence dips are a boundary cue for
  commercial detection, so padded silence is a *fake* transition the model will learn
  with enthusiasm. `dropouts[]` gives `offset_frames` and `frames` within that segment —
  mask those steps rather than trusting the audio.
- **Never join segments across a `session_id` boundary, or where
  `contiguous_with_previous` is false.** Each process gets one `session_id`, and
  `Restart=always` means a restart leaves a real gap. Only build one GRU sequence from a
  contiguous run.
- **For sample-level alignment use `frame_offset_in_session` and
  `start_from_frame_ledger`, not filenames.** Filenames are wall-clock and will drift off
  `:00:00` by the device's ppm error over long sessions; that drift is real and visible on
  purpose.
- `fabricated_ratio` / `fabricated_frames` give the padded share of a segment at a
  glance — useful for dropping a badly degraded hour from training outright.
- `drift_ppm` and `measured_input_rate_hz` describe the *crystal*: lost frames are added
  back before measuring, because otherwise a lossy stretch reads as impossible drift (a
  25% loss burst once reported -250000 ppm). Loss is reported separately as
  `stream_loss_ratio`.
- `channel_events[]` carries `observed_utc` — *observation* time from polling the TV, so a
  channel change is only localized to within one poll interval (default 30 s). webOS also
  supports subscriptions if exact change times ever matter.

## Layout

```
src/sorinity/
  config.py          SAMPLE_RATE / SEGMENT_SECONDS and RecorderConfig — the only place rates live
  recorder.py        CLI + the pump wiring capture -> resample -> segmenter
  wavrepair.py       rebuild a WAV header from file size (power cuts + Restart=always)
  audio/devices.py   device resolution, prefer_hw, rate selection
  audio/capture.py   the long-lived stream, dropout accounting, reconnect, SyntheticCapture
  audio/resample.py  soxr streaming wrapper, bypass at native 32 kHz
  audio/segmenter.py rotation, wall-clock naming, sidecars, disk guard
  metadata/channel.py optional webOS channel/app watcher (never in the audio path)
  features/ models/ dataset/ evaluate/   training: features, forest, fusion/decoder, labels, metrics
  live/              bundle loader + LiveForestDetector + `python -m sorinity.live` (+ TvMute)
  ensemble.py        stack forest + GRU out-of-fold predictions (scripts/ensemble.py)
  webos_key.py       the webOS pairing key: read from env or .env, saved there on first pairing
deploy/sorinity-recorder.service   recorder unit (written for the Jetson)
deploy/sorinity-live.service       live detector unit; Conflicts= the recorder (one capture device)
notebooks/         forest / mn10+GRU / ensemble Colab stages, talking via the HF dataset
training_data/     gitignored (on HF): recording/*.flac, labels/<genre>/ (canonical),
                   labels_txt/ (old Audacity workspace, parked)
```

## Live detector: offline and live must be the same computation

`scripts/train.py` writes `bundle-rf.npz` through `live.bundle.save_bundle`: forest,
**codebook**, stacker, frozen bias, duration prior, hysteresis and the extractor settings
read off the training features. `DetectorBundle.load` refuses anything older or
inconsistent rather than run it. `tests/test_live.py` proves the live detector, fed in odd
chunk sizes, reproduces the offline forest probability and mute decision step for step.

- **The decoder is causal.** `fuse.decode` (Viterbi with traceback) reads the future and
  is reference only. `train.py` tunes the bias and reports every latency with
  `fuse.decode_causal` / `OnlineDecoder` — what actually runs live. Don't switch back.
- **Streaming flux needs the previous frame** (`short_time(prev_mag=...)`); without it every
  step starts with flux 0 and live features drift from training.
- **Known mismatch:** offline features restart their trailing windows (20 s, 300 s
  baseline) at every hour file and their flux at every 600-step block; live never does.
  It touches the first ≤5 min of each training hour. Fixing it means carrying history
  across segments in `extract_run`, then re-extracting.
- The recorder and the live detector both open the capture device; run one at a time.

### Stacking the mn10 GRU (the ensemble stage)
- Three stages, each its own Colab notebook, talking only through the HF dataset:
  forest (`train.py` → `forest/latest/<run>/bundle-rf.npz` + `oof-rf.npz`), GRU
  (`gru/latest/`), then ensemble (`ensemble.py` → `ensemble/latest/<run>/bundle-ensemble.npz`).
  `train.py` knows nothing about the GRU; `ensemble.py` fits only the stacker + bias and
  copies the forest bundle (`live.bundle.rebundle`), refusing an `oof-rf.npz` whose
  `forest_sha256` is not that bundle's. Tuning and reporting are shared
  (`evaluate/operating_point.py`) so the two stages' numbers compare line for line.
- `oof-rf.npz` holds raw forest probabilities: role `oof` (fold models, training genres) is
  what the stacker is fitted on; role `held` (final forest, held-out genre) is only scored.
- The stacker's GRU input is `gru_oof.npz` from notebook §10: one GRU per genre, trained on the
  others (`LOGO_STEPS = TOTAL_STEPS`), the same leave-one-genre-out folds as the forest. Never
  feed it the deployed GRU's own predictions: in-sample scores make the GRU look certain.
- Grids match by index: GRU step `i` = 2 s ending at `(i+1)·0.5 s`. `models/gru_oof.py`
  allows ±1 step (rounding on a short last segment) and refuses more.
- **Run id contract.** The notebook names the trained GRU (`RUN_ID`, from its weights); the
  out-of-fold file, `gru_manifest.json` and the bundle's `gru_run_id` must all agree, and
  `sorinity.live` refuses otherwise. Retrain the GRU → re-run the ensemble (the forest
  need not be retrained).
- `live/gru.py` is a numpy port of the notebook's `MelFrontEnd` + the two ONNX files
  (dynamic time axis: a 2 s window is 200 mel frames; early steps have under 60 embeddings).
  `tests/test_gru_branch.py::test_live_gru_reproduces_the_notebook` checks it against the
  notebook's own scores once `hf/gru/latest` is downloaded.
- With `--holdout <genre>` the GRU's out-of-fold models for the other genres did see that
  genre, so the held-out score is slightly optimistic; `--holdout none` has no such leak.

Future model work (fingerprinting, new branches) belongs in `src/sorinity/` subpackages
consuming recordings through the contract above — not inside `audio/`, which is
deliberately about getting bytes to disk correctly.

## Working on this repo

- **This laptop is not the Jetson.** It is x86_64 Ubuntu with PipeWire and no capture
  device attached, so there is no AuralynX here to test against. Use `--synthetic`, or
  `--device` with a short `--segment-seconds`. The whole test suite runs with no audio
  hardware and no PortAudio: `sounddevice` is imported lazily inside `devices._sd()`
  precisely to keep it that way — don't hoist it to module scope.
- **Verify the hardware rather than trusting the part number.** The device on the Jetson
  reports as `USB PnP Audio Device` (`CARD=Device`) with a mono mic input, which may not
  match what the AuralynX box claims. Ground truth comes from
  `arecord -l` and `arecord -D hw:CARD=Device --dump-hw-params`. If it turns out stereo,
  the mono downmix is the average of the channels (`capture.downmix_to_mono`).
- Retention: the Jetson has ~417 GB free ≈ 75 days of WAV. The recorder refuses to open a
  new segment below `--min-free-gb` (default 10) and stops cleanly rather than filling the
  disk. It never deletes recordings.
- The webOS pairing key lives in the gitignored `.env` as `SORINITY_WEBOS_KEY`, never in
  source. Everything reads it through `sorinity.webos_key.read_key()` (shell env first,
  then `.env`), and a first pairing saves it with `save_key()` (mode 600) — nobody
  exports or pastes it. `aiowebostv` 1.0 binds `WebOsClient` to the running loop in
  `__init__`, so build it on the loop's thread (see `TvMute`).
- **The production Jetson**: `sorin@10.0.0.242`, repo at `~/code/sorinity`, JetPack 7.2.1
  (CUDA 13, Python 3.12). GRU runs on the GPU via PyPI `onnxruntime-gpu`; never install the
  `[gru]` extra there (CPU `onnxruntime` shadows it). The TV (`10.0.0.114`) is normally on
  HDMI 2, so webOS reports no channel and channel queries time out; mute still works.
