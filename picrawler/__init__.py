#!/usr/bin/env python3
"""PiCrawler motion framework: kinematics, gaits and servo control."""
from . import kinematics
from .gaits import MoveList
from .version import __version__

__all__ = ["Picrawler", "MoveList", "kinematics", "__version__"]


def __getattr__(name):
    # Import the hardware class lazily (it pulls in picrawler.board, which
    # loads robot_hat only for a Robot HAT) so kinematics and gaits stay
    # usable anywhere.
    if name == "Picrawler":
        from .picrawler import Picrawler
        return Picrawler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __main__():
    print(f"Picrawler {__version__} — motion framework for the SunFounder PiCrawler")
