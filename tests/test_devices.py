"""Device resolution, and the rule that only a hw: device's rate answer counts."""

from __future__ import annotations

import pytest

from sorinity.audio.devices import (
    AmbiguousDevice,
    CaptureDevice,
    DeviceNotFound,
    NoWorkableRate,
    choose_capture_rate,
    resolve_device,
)

HW_LAPTOP = CaptureDevice(0, "sof-hda-dsp: HDA Analog (hw:0,0)", 2, 48000.0)
SERVER = CaptureDevice(1, "pipewire", 64, 48000.0)
HW_USB = CaptureDevice(2, "USB PnP Audio Device: Audio (hw:1,0)", 1, 48000.0)
SERVER_AUDIO = CaptureDevice(4, "pulse: Audio bridge", 2, 48000.0)
DEVICES = [HW_LAPTOP, SERVER, HW_USB, SERVER_AUDIO]


def test_classifies_hw_and_sound_server():
    assert HW_USB.is_hw and not HW_USB.is_sound_server
    assert SERVER.is_sound_server and not SERVER.is_hw


def test_resolves_by_substring_index_and_exact_name():
    assert resolve_device("usb pnp", devices=DEVICES) is HW_USB
    assert resolve_device(2, devices=DEVICES) is HW_USB
    assert resolve_device("pipewire", devices=DEVICES) is SERVER


def test_prefers_hw_among_substring_matches():
    """'Audio' matches both; the hw: one wins because the other may resample."""
    assert resolve_device("Audio", devices=DEVICES, prefer_hw=True) is HW_USB
    with pytest.raises(AmbiguousDevice):
        resolve_device("Audio", devices=[SERVER_AUDIO, HW_USB], prefer_hw=False)


def test_exact_name_beats_the_hw_preference():
    """An exact name is an explicit choice, so it is honored (with a warning)."""
    assert resolve_device("pipewire", devices=DEVICES, prefer_hw=True) is SERVER


def test_missing_device_lists_the_alternatives():
    with pytest.raises(DeviceNotFound, match="USB PnP"):
        resolve_device("auralynx", devices=DEVICES)


def test_native_32k_on_hw_device_skips_resampling():
    choice = choose_capture_rate(HW_USB, probe=lambda rate, ch: True)
    assert choice == type(choice)(rate=32000, channels=1, needs_resample=False)


def test_hw_device_without_32k_falls_back_and_resamples():
    choice = choose_capture_rate(HW_USB, probe=lambda rate, ch: rate == 48000)
    assert (choice.rate, choice.needs_resample) == (48000, True)


def test_sound_server_32k_claim_is_ignored():
    """A sound server accepts 32 kHz and converts behind our back, so believing
    it would mean recording resampled audio while thinking it was native."""
    choice = choose_capture_rate(SERVER, probe=lambda rate, ch: True)
    assert choice.rate == 48000 and choice.needs_resample is True


def test_no_workable_rate_raises():
    with pytest.raises(NoWorkableRate):
        choose_capture_rate(HW_USB, probe=lambda rate, ch: False)


def test_stereo_device_captures_two_channels_for_downmix():
    assert choose_capture_rate(HW_LAPTOP, probe=lambda rate, ch: rate == 48000).channels == 2
