"""zoe-voice: an expressive, MIDI-style voice engine for Zoe.

    from zoe_voice import Zoe
    zoe = Zoe("zoe")
    perf = zoe.respond("Oh, that's a lovely idea!", user_text="guess what, the synth works!")
    perf.save("reply.wav"); print(perf.policy, perf.state)
"""
from .engine import Performance, Renderer, Zoe
from .score import parse, to_markup

__all__ = ["Zoe", "Performance", "Renderer", "parse", "to_markup"]
__version__ = "0.1.0"
