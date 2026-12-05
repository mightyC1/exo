"""Opt-out of the Metal wired limit (macOS 27 + monolithic residency set).

Problem
-------
The pinned MLX (0.32.0-dev, April 2026 base) keeps every wired allocation in
ONE MTLResidencySet and requests residency exactly once. macOS 27 decides GPU
residency per set: whenever that set lapses, the driver wires the whole set
again before the next command buffer runs. With a ~380 GiB shard that is a
multi-hundred-GiB unwire/rewire cycle about every two seconds during decode
(measured on M5 Ultra / macOS 27.2.1: "Pages wired down" swinging between
~114 and ~404 GiB, decode ~1 tok/s, no memory pressure, compressor idle).

Upstream fixed this by splitting the set (ml-explore/mlx#4211) and by adding a
residency refresh (ml-explore/mlx#4633). Neither is in the pin.

Fix
---
With EXO_MLX_NO_WIRED_LIMIT=1 every ``mx.set_wired_limit()`` call in this
process becomes a no-op and the limit stays at MLX's default of 0. No
allocation enters the residency set, so there is nothing to lapse: Metal wires
buffers per command buffer, as it did before residency sets existed.

This covers exo's own ``set_wired_limit_for_model`` and mlx-lm's
``wired_limit`` context manager and ``BatchGenerator`` (all of them go through
``mx.set_wired_limit``).

Knobs
-----
EXO_MLX_NO_WIRED_LIMIT   1/true/yes/on enables the opt-out. Default off:
                         behaviour is unchanged unless the variable is set.
"""

from __future__ import annotations

import os

_TRUTHY = {"1", "true", "yes", "on"}


def enabled() -> bool:
    return os.environ.get("EXO_MLX_NO_WIRED_LIMIT", "").strip().lower() in _TRUTHY


def _log(message: str) -> None:
    try:
        from loguru import logger

        logger.info(message)
    except Exception:
        print(message, flush=True)


def install() -> bool:
    """Neutralise ``mx.set_wired_limit`` when the opt-out is enabled.

    Must run before the model is loaded. Returns True if the opt-out is active.
    """
    if not enabled():
        return False

    import mlx.core as mx

    def _noop_set_wired_limit(limit: int) -> int:  # noqa: ARG001
        return 0

    try:
        # Drop anything a previous caller may already have wired.
        mx.set_wired_limit(0)
    except Exception as exc:  # never take the runner down over this
        _log(f"[WIRED] could not reset the wired limit: {exc!r}")

    mx.set_wired_limit = _noop_set_wired_limit
    metal = getattr(mx, "metal", None)
    if metal is not None and hasattr(metal, "set_wired_limit"):
        metal.set_wired_limit = _noop_set_wired_limit

    _log("[WIRED] EXO_MLX_NO_WIRED_LIMIT=1: wired limit stays 0 (no residency set)")
    return True
