"""Post-processing of an ``IonDynamicsResult`` trajectory."""
from __future__ import annotations

import numpy as np

from qtm.crystal import Crystal
from .rdist import RDist

__all__ = ["msd", "vacf", "rdf"]


def msd(coords: np.ndarray) -> np.ndarray:
    """Mean squared displacement from the first frame (Bohr^2), per frame.
    ``coords`` is (nframes, numatoms, 3), unwrapped."""
    d = coords - coords[0]
    return np.mean(np.sum(d**2, axis=2), axis=1)


def vacf(vel: np.ndarray) -> np.ndarray:
    """Velocity autocorrelation with the first frame, normalised to 1 at t=0."""
    c = np.mean(np.sum(vel * vel[0], axis=2), axis=1)
    return c / c[0]


def rdf(crystal: Crystal, coords: np.ndarray, rmax=(0.5, 0.5, 0.5),
        num_bins: int = 1000, every: int = 1):
    """Radial distribution function averaged over the frames of ``coords``
    (taking one frame in ``every``). Returns r, mean g(r), std of g(r)."""
    rmax = np.asarray(rmax, dtype=float)
    g = []
    for frame in coords[::every]:
        r, g_r = RDist(crystal, frame, rmax, num_bins)
        g.append(g_r)
    g = np.array(g)
    return r, g.mean(axis=0), g.std(axis=0)
