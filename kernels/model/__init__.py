"""Opt-in native model execution helpers; eager behavior remains the default."""

from .native import make_adamw, optimized

__all__ = ["make_adamw", "optimized"]
