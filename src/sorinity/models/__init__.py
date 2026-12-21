"""Models. Training code may import torch or sklearn; the live path may not.

Anything under ``models`` that runs during inference is plain numpy reading a
``.npz`` bundle. That is what lets the Jetson serve this with no new
dependencies -- no JetPack torch wheel, no TensorRT conversion -- for a model
whose forward pass is well under a megaflop per step.
"""
