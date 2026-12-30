"""Shared test helpers for the ``quip_msa`` Python binding tests."""

from __future__ import annotations

import numpy as np


def ring(n: int):
    """A unit-weight ring every kernel accepts; ``planted`` satisfies every bond."""

    def spin(i: int) -> int:
        return 1 if ((i * 2_654_435_761) >> 7) & 1 else -1

    planted = np.array([spin(i) for i in range(n)], dtype=np.int8)
    edges = np.array([(i, (i + 1) % n) for i in range(n)], dtype=np.int64)
    j = np.array([-float(planted[u]) * float(planted[v]) for u, v in edges])
    return np.zeros(n), edges, j, planted
