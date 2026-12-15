"""Live inference: capture audio in, a mute decision out every 0.5 s.

``bundle`` loads what ``scripts/train.py`` wrote; ``detector`` runs it one
step at a time with the same feature code, forest, stacker, bias, decoder and
hysteresis the training report measured; ``python -m sorinity.live`` wires it
to the capture device (or a file) and, optionally, the TV's mute.
"""

from .bundle import BundleError, DetectorBundle
from .detector import LiveForestDetector, StepDecision

__all__ = ["BundleError", "DetectorBundle", "LiveForestDetector", "StepDecision"]
