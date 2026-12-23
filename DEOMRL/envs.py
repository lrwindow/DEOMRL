"""Access to the benchmark environments.

The multi-objective environments (``MOHalfCheetahDR-v5``,
``MOHopperDR-v5``, ``MOHumanoidDR-v5``, ``MOLunarLanderDR-v0``) are defined
in the MORL-GB repository.  Set ``MORL_GB_ROOT`` to its checkout directory so
that ``envs.register_envs`` is importable.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REGISTERED = False


def _morl_gb_root() -> Path | None:
    root = os.environ.get("MORL_GB_ROOT")
    if not root:
        return None
    return Path(root).expanduser().resolve()


def register_envs() -> None:
    """Register the MORL-GB Gymnasium environments once."""
    global _REGISTERED
    if _REGISTERED:
        return
    root = _morl_gb_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from envs.register_envs import register_envs as _register

    _register()
    _REGISTERED = True
