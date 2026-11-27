# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""LiveFoley: streaming video(+text)-to-audio generation, 48 kHz stereo."""

__version__ = "1.0.0"


def __getattr__(name):
    if name == "LiveFoleyPipeline":
        from .pipeline import LiveFoleyPipeline
        return LiveFoleyPipeline
    raise AttributeError(name)
