# sorinity

Commercial squasher for live TV. An HDMI audio extractor taps the TV feed, a USB capture
device digitizes it at 32 kHz for a Jetson Orin Nano, and a detector decides every 0.5 s
whether an ad is playing. During an ad it mutes the TV over webOS.

| part | what it does | where |
| --- | --- | --- |
| **Recorder** | gapless one-hour 32 kHz WAV segments + JSON sidecars, for training data | `src/sorinity/audio/`, `sorinity.recorder` |
| **Forest** | handcrafted audio features → random forest | `scripts/features.py`, `scripts/train.py` |
| **mn10 + GRU** | EfficientAT mn10 embeddings of 2 s windows → GRU over the last 30 s | `notebooks/sorinity_mn10_gru.ipynb` (Colab GPU) |
| **Ensemble** | logistic regression stacking forest + GRU, bias tuned to a false-mute budget | `scripts/ensemble.py` |
| **Live detector** | all of the above, streaming, causal decoder + hysteresis, mutes the TV | `src/sorinity/live/`, `sorinity.live` |

See [CLAUDE.md](CLAUDE.md) for the invariants the recorder protects (32 kHz, device clock
vs wall clock, gapless segmentation), the sidecar contract, and how the training stages
fit together.

---

## Install

Laptop (development, training, replaying recordings):

```bash
sudo apt install -y libportaudio2 libsndfile1 python3-venv
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,tv,train,gru]'
.venv/bin/python -m pytest              # needs no audio hardware
sudo usermod -aG audio $USER            # log out and back in
```

### Jetson install

The Jetson (JetPack 7.2.1, CUDA 13, Python 3.12) runs the GRU on its GPU. Install
`onnxruntime-gpu`, which has a JetPack 7 aarch64 build on PyPI, and **not** the `[gru]`
extra: its CPU-only `onnxruntime` would shadow the GPU build.

```bash
.venv/bin/pip install -e '.[tv]' onnxruntime-gpu
.venv/bin/python -c "import onnxruntime as o; print(o.get_available_providers())"
# must list CUDAExecutionProvider
```

`libportaudio2` is a hard requirement of `sounddevice` and is not installable via pip.
Python 3.10+.

---

## Live detector

```bash
# Replay a recording first (any 32 kHz file; prints MUTE/unmute as it goes)
.venv/bin/python -m sorinity.live --bundle work/models/ensemble-b0/bundle-ensemble.npz \
    --gru work/gru/latest --file some_hour.flac

# Live from the capture device, muting the TV
.venv/bin/python -m sorinity.live --bundle work/models/ensemble-b0/bundle-ensemble.npz \
    --gru work/gru/latest --device "USB PnP" --mute 10.0.0.114
```

- Without `--mute` it only prints its decisions; the TV is not touched.
- **TV pairing is automatic.** The webOS key lives in the repo's gitignored `.env`
  (`SORINITY_WEBOS_KEY`) and is read from there. If there is none, the first `--mute`
  run shows a prompt on the TV: accept it once and the key is saved to `.env`.
  `scripts/webos_mute_probe.py 10.0.0.114` checks the connection (and pairs the same way).
- The recorder and the detector both open the capture device: run one at a time.
- Ctrl-C or SIGTERM unmutes the TV before exiting.
- As a service: `deploy/sorinity-live.service` (it stops the recorder when started).

The bundle comes from `scripts/ensemble.py` and the GRU export from the Hugging Face
dataset's `gru/latest/`. Both must be from the same GRU run, or the detector refuses.

## Training

Three stages, each a Colab notebook, talking through the private Hugging Face dataset:

1. `notebooks/sorinity_forest_colab.ipynb`: the forest + its out-of-fold predictions.
   Inputs packed locally with `scripts/pack_forest_inputs.py --push`.
2. `notebooks/sorinity_mn10_gru.ipynb`: embeddings, GRU, out-of-fold predictions, ONNX export.
3. `notebooks/sorinity_ensemble.ipynb` (or `scripts/ensemble.py` locally): stacks the two.

Choosing the operating point needs no retraining, only the ~3 min ensemble step:

```bash
# --budget:        false-mute seconds per content hour you accept
# --ad-min-s:      shortest ad break the decoder believes in
# --content-min-s: shortest programme stretch between breaks
scripts/ensemble.py FOREST_RUN --gru-oof gru_oof.npz \
    --budget 200 --ad-min-s 61.5 --content-min-s 20
```

The bias is chosen as the highest-recall setting within `--budget`; the printed tradeoff
curve shows the alternatives. Labels: Audacity label tracks in `training_data/labels/`
(canonical), ingested with `scripts/ingest_labels.py` into `labels/labels.jsonl`.
`training_data/` itself is gitignored and lives on the Hugging Face dataset.

## Pick a device

```bash
.venv/bin/python -m sorinity.recorder --list-devices
arecord -l
arecord -D hw:0,0 --dump-hw-params      # native rate, channels, PERIOD_SIZE limits
```

Always choose a `(hw:...)` entry. A sound-server device (`pipewire`, `pulse`, `default`,
`sysdefault`) resamples invisibly and will *accept* a 32 kHz request while converting
underneath, so its answer cannot be trusted. Devices are matched by name substring, not
card index, so a reboot that renumbers cards will not break the service.

Current rig: `USB PnP Audio Device: Audio (hw:0,0)` — stereo, 48 kHz only, S16_LE. The
recorder downmixes to mono and resamples 48000 → 32000 with soxr.

---

## Running by hand

```bash
# 35-second check — confirm levels and that nothing is fabricated
.venv/bin/python -m sorinity.recorder --device "USB PnP" \
    --segment-seconds 10 --max-seconds 35 --out /tmp/smoke

# One full hour, in the foreground, Ctrl-C to stop
.venv/bin/python -m sorinity.recorder --device "USB PnP" \
    --out raw_recordings --max-seconds 3700

# Record indefinitely in the foreground
.venv/bin/python -m sorinity.recorder --device "USB PnP" --out raw_recordings

# With channel/app labels in the sidecars (key read from .env; nothing while the TV is on HDMI)
.venv/bin/python -m sorinity.recorder \
    --device "USB PnP" --out raw_recordings --webos-host 10.0.0.114

# No hardware at all (generated audio)
.venv/bin/python -m sorinity.recorder --synthetic --segment-seconds 2 --max-seconds 7 --out /tmp/syn
```

Ctrl-C (SIGINT) and SIGTERM both shut down gracefully: the in-progress segment is closed
with its true frame count, marked `complete: false`, and renamed off `.part`. Nothing is
lost and no orphan is left behind.

Useful flags: `--min-free-gb` (default 10), `--no-align-to-hour`, `--blocksize` (leave at
0 — see CLAUDE.md), `--channel-poll-seconds`, `--log-level DEBUG`, `--no-repair-orphans`.

---

## Running as a service

The unit is written for the production Jetson (`User=sorin`, `/home/sorin/code/sorinity`).
On another host, edit `User=`, `WorkingDirectory=` and `--device` first. One-time install:

```bash
sudo cp deploy/sorinity-recorder.service /etc/systemd/system/
sudo systemctl daemon-reload
```

### Start and stop

```bash
sudo systemctl start sorinity-recorder       # start now (not at boot)
sudo systemctl stop sorinity-recorder        # graceful: finalizes the current segment
sudo systemctl restart sorinity-recorder     # new session_id, breaks contiguity
sudo systemctl enable sorinity-recorder      # start at every boot
sudo systemctl enable --now sorinity-recorder   # start at boot AND right now
sudo systemctl disable sorinity-recorder     # stop starting at boot (does not stop it now)
```

`enable --now` begins recording **indefinitely** — until stopped, or until the disk
guard trips. It also restarts automatically after a crash.

### Status

```bash
systemctl status sorinity-recorder           # running? last exit? recent log lines
systemctl is-active sorinity-recorder        # "active" / "inactive" / "failed"
systemctl is-enabled sorinity-recorder       # starts at boot?
systemctl show sorinity-recorder -p NRestarts   # how often has it come back
```

### Logs

```bash
journalctl -u sorinity-recorder -f           # follow live (Ctrl-C stops WATCHING, not recording)
journalctl -u sorinity-recorder -n 100       # last 100 lines
journalctl -u sorinity-recorder --since "1 hour ago"
journalctl -u sorinity-recorder -p warning   # only warnings and errors — dropouts live here
journalctl -u sorinity-recorder -b           # this boot only
journalctl -u sorinity-recorder --since today | grep -c 'padding'   # dropout count today
journalctl --disk-usage                      # journal size
```

After editing the unit file:

```bash
sudo systemctl daemon-reload && sudo systemctl restart sorinity-recorder
```

---

## Checking the data

```bash
scripts/health.py                            # defaults to raw_recordings/
scripts/health.py raw_recordings --days 1    # just the last day
```

Reports coverage, session count and contiguity breaks, fabricated-silence share, drift
range, segment-size consistency, and disk headroom. Exits non-zero on a problem, so it
works as a cron check.

A healthy complete segment reads `frames: 115200000`, `duration_s: 3600.0`,
`fabricated_ratio: 0.0`, `complete: true`.

```bash
# Levels and clipping — peak -3..-12 dBFS, rms -20..-30 dBFS, clipped=0
.venv/bin/python - <<'PY'
import soundfile as sf, numpy as np, json, glob
for w in sorted(glob.glob('raw_recordings/*.wav'))[-3:]:
    a, _ = sf.read(w, dtype='int16'); j = json.load(open(w.replace('.wav', '.json')))
    peak, rms = int(np.abs(a).max()), float(np.sqrt((a.astype(np.float64)**2).mean()))
    db = lambda v: 20 * np.log10(max(v, 1) / 32768)
    print(f"{w.split('/')[-1]} peak={db(peak):+6.1f} rms={db(rms):+6.1f} dBFS "
          f"clipped={int((np.abs(a) >= 32767).sum())} fab={j['fabricated_ratio']:.4f}")
PY

# L/R balance straight off the device — a dead channel hides in a mono mix as just -6 dB
arecord -D hw:0,0 -f S16_LE -c 2 -r 48000 -d 5 /tmp/lr.wav
.venv/bin/python -c "
import soundfile as sf, numpy as np
a,_ = sf.read('/tmp/lr.wav', dtype='int16'); a = a.astype(np.float64)
db = lambda v: 20*np.log10(max(v,1)/32768)
L, R = np.sqrt((a[:,0]**2).mean()), np.sqrt((a[:,1]**2).mean())
print(f'L {db(L):+6.1f} dBFS  R {db(R):+6.1f} dBFS  delta {db(L)-db(R):+.1f} dB')
print('correlation', round(float(np.corrcoef(a[:,0], a[:,1])[0,1]), 3))"

du -sh raw_recordings/                       # 230 MB/hr, 5.15 GiB/day
df -h .
ls raw_recordings/*.wav | wc -l
```

---

## Repair and retention

```bash
# A power cut leaves a .wav.part with an unfinalized header. The recorder repairs
# orphans at startup; this does it manually.
scripts/repair_wav.py --all raw_recordings/
scripts/repair_wav.py raw_recordings/2026-11-11_05-00-00.wav.part
```

The recorder **never deletes recordings**. Below `--min-free-gb` it logs an error and
stops cleanly rather than filling the disk. To prune oldest-first, dry-run before
deleting, and never touch `.part` files or the newest segment:

```bash
ls -1 raw_recordings/*.wav | head -24                 # review what would go
ls -1 raw_recordings/*.wav | head -24 | while read w; do rm -v "$w" "${w%.wav}.json"; done
```

---

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `PortAudio library not found` | `sudo apt install libportaudio2` |
| `No capture device matching ...` | run `--list-devices`; the error lists every candidate |
| `matches several capture devices` | make `--device` more specific; ambiguity is never guessed |
| Non-zero `fabricated_ratio` | capture settings wrong for the device. Compare against `arecord` on the same device — if `arecord` is clean, it is the settings. Ensure `--blocksize 0` |
| Recording is silent / peak < −40 dBFS | wrong jack on the extractor, or nothing connected |
| Peak pinned at 0.0 dBFS, high `clipped` | line level into a mic input (~30 dB too hot). Add an inline attenuator or lower capture gain in `alsamixer` |
| Service restarts every 5 s | disk guard tripping. `RestartPreventExitStatus=3` in the unit makes "disk full" stay stopped |
| Stale `.wav.part` files | a hard kill. `scripts/repair_wav.py --all raw_recordings/` |
| Many sessions / contiguity breaks | the service is crashing — check `journalctl -p warning`. Never join segments across a break |
| Filenames drifting off `:00:00` | real device-clock drift, reported as `drift_ppm`. Expected and recorded; no samples are lost |
