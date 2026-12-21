"""Capture device discovery and rate selection.

Two things here protect the dataset:

1. We open ALSA ``hw:`` devices directly. Routing capture through a sound server
   (PipeWire, PulseAudio, ``default``, ``dmix``) lets it resample behind our back,
   and — worse — makes a 32 kHz support check *lie*: the server cheerfully accepts
   32 kHz and converts, so we would believe we had native 32 kHz when we did not.
2. Rate selection therefore only trusts a ``hw:`` device's answer, and otherwise
   captures at the device's real rate and resamples explicitly.

``sounddevice`` is imported lazily so the rest of the package (and the whole test
suite) works on machines without PortAudio installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Sequence

from ..config import CANDIDATE_CAPTURE_RATES, SAMPLE_RATE

log = logging.getLogger(__name__)

#: Virtual devices that may resample invisibly. Matched on the part before ":".
SOUND_SERVER_NAMES = frozenset(
    {"pipewire", "pulse", "default", "sysdefault", "dmix", "dsnoop", "jack", "null"}
)


class NoPortAudio(RuntimeError):
    """PortAudio is missing; audio capture is impossible on this machine."""


class DeviceNotFound(LookupError):
    pass


class AmbiguousDevice(LookupError):
    pass


class NoWorkableRate(RuntimeError):
    pass


def _sd():
    """Import sounddevice, turning the bare OSError into actionable advice."""
    try:
        import sounddevice
    except OSError as exc:  # pragma: no cover - depends on host packages
        raise NoPortAudio(
            f"{exc}. Install the system library: sudo apt install libportaudio2"
        ) from exc
    return sounddevice


@dataclass(frozen=True)
class CaptureDevice:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float

    @property
    def is_hw(self) -> bool:
        """True for a direct ALSA hardware device, e.g. ``USB Audio (hw:1,0)``."""
        return "(hw:" in self.name

    @property
    def is_sound_server(self) -> bool:
        return self.name.split(":")[0].strip().lower() in SOUND_SERVER_NAMES

    def describe(self) -> str:
        kind = "hw" if self.is_hw else ("sound-server" if self.is_sound_server else "other")
        return (
            f"[{self.index}] {self.name} "
            f"({self.max_input_channels}ch, default {self.default_samplerate:g} Hz, {kind})"
        )


def list_capture_devices() -> list[CaptureDevice]:
    sd = _sd()
    devices = []
    for index, raw in enumerate(sd.query_devices()):
        if raw["max_input_channels"] > 0:
            devices.append(
                CaptureDevice(
                    index=index,
                    name=raw["name"],
                    max_input_channels=int(raw["max_input_channels"]),
                    default_samplerate=float(raw["default_samplerate"]),
                )
            )
    return devices


def format_device_table(devices: Sequence[CaptureDevice] | None = None) -> str:
    devices = list_capture_devices() if devices is None else devices
    if not devices:
        return "No capture devices found."
    lines = ["Capture devices (prefer the (hw:...) entries — see devices.py):"]
    lines += [f"  {d.describe()}" for d in devices]
    return "\n".join(lines)


def resolve_device(
    spec: str | int | None,
    *,
    prefer_hw: bool = True,
    devices: Sequence[CaptureDevice] | None = None,
) -> CaptureDevice:
    """Find the capture device named by ``spec``.

    ``spec`` may be a device index, an exact name, or a case-insensitive
    substring (so ``--device "USB Audio"`` works). ``None`` falls back to
    PortAudio's default input.
    """
    devices = list_capture_devices() if devices is None else list(devices)
    if not devices:
        raise DeviceNotFound("No capture devices available.")

    if spec is None:
        chosen = _default_device(devices)
    elif isinstance(spec, int) or (isinstance(spec, str) and spec.lstrip("-").isdigit()):
        index = int(spec)
        matches = [d for d in devices if d.index == index]
        if not matches:
            raise DeviceNotFound(f"No capture device with index {index}.\n{format_device_table(devices)}")
        chosen = matches[0]
    else:
        chosen = _match_by_name(spec, devices, prefer_hw=prefer_hw)

    if chosen.is_sound_server:
        log.warning(
            "Capturing through %r, which is a sound server: it can resample "
            "invisibly and will accept 32 kHz even if the hardware cannot. "
            "Pass --device with a (hw:...) entry for trustworthy audio.",
            chosen.name,
        )
    return chosen


def _default_device(devices: Sequence[CaptureDevice]) -> CaptureDevice:
    sd = _sd()
    try:
        index = sd.default.device[0]
    except Exception:  # pragma: no cover - defensive
        index = None
    for device in devices:
        if device.index == index:
            return device
    return devices[0]


def _match_by_name(
    spec: str, devices: Sequence[CaptureDevice], *, prefer_hw: bool
) -> CaptureDevice:
    needle = spec.lower()
    exact = [d for d in devices if d.name.lower() == needle]
    candidates = exact or [d for d in devices if needle in d.name.lower()]

    if not candidates:
        raise DeviceNotFound(f"No capture device matching {spec!r}.\n{format_device_table(devices)}")

    if prefer_hw and len(candidates) > 1:
        hw = [d for d in candidates if d.is_hw]
        if hw:
            candidates = hw

    if len(candidates) > 1:
        listing = "\n".join(f"  {d.describe()}" for d in candidates)
        raise AmbiguousDevice(f"{spec!r} matches several capture devices:\n{listing}")

    return candidates[0]


@dataclass(frozen=True)
class RateChoice:
    rate: int
    channels: int
    needs_resample: bool


def choose_capture_rate(
    device: CaptureDevice,
    *,
    target: int = SAMPLE_RATE,
    candidates: Sequence[int] = CANDIDATE_CAPTURE_RATES,
    probe: Callable[[int, int], bool] | None = None,
) -> RateChoice:
    """Pick the rate to open the device at.

    Native ``target`` is used when the device genuinely supports it, which skips
    resampling entirely. Otherwise we take the first workable candidate rate and
    resample explicitly. On a sound-server device a successful ``target`` probe
    proves nothing, so we deliberately ignore it and resample instead.
    """
    channels = min(device.max_input_channels, 2)
    if channels < 1:
        raise NoWorkableRate(f"{device.name!r} reports no input channels.")

    probe = probe or _make_probe(device)
    trust_native = device.is_hw

    if trust_native and probe(target, channels):
        log.info(
            "%s: opening natively at %d Hz (device default %g Hz) — no resampling.",
            device.name, target, device.default_samplerate,
        )
        return RateChoice(rate=target, channels=channels, needs_resample=False)

    if not trust_native:
        log.warning(
            "%s is not a direct hw: device, so its 32 kHz answer is untrustworthy; "
            "capturing at its native rate and resampling explicitly.",
            device.name,
        )

    tried = []
    for rate in (*candidates, int(device.default_samplerate)):
        if rate in tried or rate == target:
            continue
        tried.append(rate)
        if probe(rate, channels):
            log.info(
                "%s: capturing %dch at %d Hz (device default %g Hz), resampling to %d Hz.",
                device.name, channels, rate, device.default_samplerate, target,
            )
            return RateChoice(rate=rate, channels=channels, needs_resample=True)

    raise NoWorkableRate(
        f"{device.name!r} accepted none of {[target, *tried]} Hz at {channels}ch."
    )


def _make_probe(device: CaptureDevice) -> Callable[[int, int], bool]:
    sd = _sd()

    def probe(rate: int, channels: int) -> bool:
        try:
            sd.check_input_settings(
                device=device.index, channels=channels, samplerate=rate, dtype="int16"
            )
            return True
        except Exception:
            return False

    return probe
