# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Sorinity is a commercial squasher for live TV. An HDMI 2.0 audio extractor taps the TV
feed and emits analog L/R; a USB capture device digitizes it for a Jetson Orin Nano 8GB,
which runs continuous inference — an EfficientAT head generating features, a GRU
classifying time-series audio windows, plus audio fingerprinting to match known ads. A
detection mutes the TV over webOS.

**Only the data collection pipeline exists today.** The model and fingerprinting stages
are not written yet; `src/sorinity/` currently holds the recorder that produces their
training data.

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

# Verify the far end of the pipeline
SORINITY_WEBOS_KEY=<key> scripts/webos_mute_probe.py 10.0.0.114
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
deploy/sorinity-recorder.service
```

Future model work (EfficientAT features, GRU, fingerprinting) belongs in new
`src/sorinity/` subpackages consuming `raw_recordings/` through the contract above — not
inside `audio/`, which is deliberately about getting bytes to disk correctly.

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
- The webOS pairing key belongs in `SORINITY_WEBOS_KEY` (a gitignored `.env`), not in
  source.
