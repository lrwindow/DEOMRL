"""Preference weight generation."""
from __future__ import annotations

from functools import lru_cache

from pymoo.util.ref_dirs import get_reference_directions


@lru_cache(maxsize=None)
def equally_spaced_weights(dim: int, n: int, seed: int = 42):
    """Riesz s-energy weights on the simplex, as used by the MORL-GB protocol."""
    return list(get_reference_directions("energy", dim, n, seed=seed))
