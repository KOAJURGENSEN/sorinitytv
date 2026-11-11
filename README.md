# sorinity

Commercial squasher for live TV: continuous 32 kHz audio capture on a Jetson Orin Nano,
EfficientAT + GRU inference and audio fingerprinting to spot ads, and a webOS mute.

Phase 1 — the data collection pipeline — is implemented: a continuous recorder that
writes back-to-back one-hour mono 16-bit WAV segments at 32 kHz into `raw_recordings/`,
timestamped to the second, each with a JSON sidecar describing its exact place on the
sample timeline.

See [CLAUDE.md](CLAUDE.md) for the invariants the recorder exists to protect (32 kHz,
device-clock vs wall-clock separation, gapless segmentation) and the sidecar contract
downstream training code must honor.

---

## Install

```bash
sudo apt install -y libportaudio2 libsndfile1 python3-venv
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,tv]'
.venv/bin/python -m pytest              # 57 passed; needs no audio hardware
sudo usermod -aG audio $USER            # log out and back in
```

`libportaudio2` is a hard requirement of `sounddevice` and is not installable via pip.
Python 3.10+.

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

# With channel/app labels in the sidecars
SORINITY_WEBOS_KEY=<key> .venv/bin/python -m sorinity.recorder \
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

One-time install (edit `User=`, `WorkingDirectory=`, and `--device` for the host first):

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
