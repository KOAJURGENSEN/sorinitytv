# sorinity

Commercial squasher for live TV: continuous 32 kHz audio capture on a Jetson Orin Nano,
EfficientAT + GRU inference and audio fingerprinting to spot ads, and a webOS mute.

Phase 1 — the data collection pipeline — is implemented: a continuous recorder that
writes back-to-back one-hour mono 16-bit WAV segments at 32 kHz into `raw_recordings/`,
timestamped to the second, each with a JSON sidecar describing its exact place on the
sample timeline.

```bash
sudo apt install -y libportaudio2
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,tv]'
.venv/bin/python -m pytest
.venv/bin/python -m sorinity.recorder --list-devices
.venv/bin/python -m sorinity.recorder --device "USB PnP" --out raw_recordings
```

See [CLAUDE.md](CLAUDE.md) for the invariants the recorder exists to protect (32 kHz,
device-clock vs wall-clock separation, gapless segmentation) and the sidecar contract
downstream training code must honor.
