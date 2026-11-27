"""Create configured built-in PIC algorithms on demand."""
from __future__ import annotations

from importlib import import_module

from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC, PICAlgorithm


_BUILTINS = {
    "naive": "NaiveAlgorithm",
    "hypic": "HYPICAlgorithm",
    "redknot": "RedKnotAlgorithm",
    "cacheblend": "CacheBlendAlgorithm",
    "a3": "A3Algorithm",
    "epic": "EPICAlgorithm",
}


def get_algorithm(name: str, settings=None) -> PICAlgorithm:
    """Create a built-in algorithm with the supplied settings."""
    if name not in _BUILTINS:
        raise KeyError(f"unknown PIC backend {name!r}, known: {_BUILTINS}")
    constructor = getattr(import_module(f"nebula.algorithms.{name}"), _BUILTINS[name])
    algorithm = constructor() if settings is None else constructor(settings)
    if not isinstance(algorithm, PICAlgorithm):
        raise TypeError("algorithm constructor must return PICAlgorithm")
    if not isinstance(algorithm.name, str) or algorithm.name != name:
        raise ValueError("PIC algorithm name must match the requested name")
    if not isinstance(algorithm, (FullAttentionPIC, LinearAttentionPIC)):
        raise ValueError("PIC algorithm requires at least one attention capability")
    return algorithm
