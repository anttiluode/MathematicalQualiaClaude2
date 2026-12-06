"""Checks of the loop geometry on planted data.  Run:  python -m pytest tests -q
(or just  python tests/test_geometry.py)."""
import os
import sys

import numpy as np
from scipy.stats import ortho_group

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mq import geometry as geo  # noqa: E402


def planted_rotation(angles, k, seed=0):
    """Orthogonal k x k with the given plane angles (rest fixed), random basis."""
    D = np.eye(k)
    for j, t in enumerate(angles):
        c, s = np.cos(t), np.sin(t)
        D[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [[c, -s], [s, c]]
    Q = ortho_group.rvs(k, random_state=seed)
    return Q @ D @ Q.T


def test_planes_recover_planted_angles():
    k, ang = 16, [1.1, 0.7, 0.3]
    H = planted_rotation(ang, k)
    planes = geo.rotation_planes(H)
    got = [round(t, 6) for t, Z in planes if Z.shape[1] == 2][:3]
    assert np.allclose(got, ang), got
    assert abs(geo.wilson(H) - (k - 6 + 2 * sum(np.cos(ang))) / k) < 1e-9


def test_gauge_invariance():
    k = 12
    H = planted_rotation([0.9, 0.4], k, seed=1)
    Q = ortho_group.rvs(k, random_state=2)
    assert np.allclose(geo.angle_spectrum(H), geo.angle_spectrum(Q.T @ H @ Q))


def test_rigid_loop_is_flat():
    """Bands that are exact rotations of each other: fitted loop closes, H = I."""
    rng = np.random.default_rng(0)
    N, k = 2000, 32
    S = rng.standard_normal((N, k))
    R1, R2 = ortho_group.rvs(k, random_state=3), ortho_group.rvs(k, random_state=4)
    Y = {"S": S, "W": S @ R1, "M": S @ R1 @ R2}
    idx = np.arange(N)
    H, _, cos = geo.loop_maps(Y, ["S", "W", "M"], idx, idx)
    assert np.allclose(H, np.eye(k), atol=1e-8)
    assert min(cos) > 0.999


def _spd(k, rng, spread):
    Q = ortho_group.rvs(k, random_state=int(rng.integers(1e6)))
    return Q @ np.diag(np.exp(rng.uniform(-spread, spread, k))) @ Q.T


def test_noncommuting_stretch_makes_holonomy():
    """Thomas-Wigner: stretches that do not commute leave a rotation around the
    loop; co-diagonal (commuting) stretches leave none."""
    rng = np.random.default_rng(1)
    N, k = 20000, 8
    S = rng.standard_normal((N, k))
    S = S @ np.linalg.inv(np.linalg.cholesky(np.cov(S.T)).T)  # whiten exactly
    idx = np.arange(N)
    # commuting: both stretches diagonal in the same basis
    Q = ortho_group.rvs(k, random_state=5)
    P1 = Q @ np.diag(np.exp(rng.uniform(-.7, .7, k))) @ Q.T
    P2 = Q @ np.diag(np.exp(rng.uniform(-.7, .7, k))) @ Q.T
    Hc, _, _ = geo.loop_maps({"S": S, "W": S @ P1, "M": S @ P1 @ P2}, ["S", "W", "M"], idx, idx)
    # non-commuting: independent eigenbases
    P1n, P2n = _spd(k, rng, 1.0), _spd(k, rng, 1.0)
    Hn, _, _ = geo.loop_maps({"S": S, "W": S @ P1n, "M": S @ P1n @ P2n}, ["S", "W", "M"], idx, idx)
    assert geo.angle_spectrum(Hc).max() < 1e-4, geo.angle_spectrum(Hc)
    assert geo.angle_spectrum(Hn).max() > 0.05, geo.angle_spectrum(Hn)
    # and G (stretch kept) closes exactly for noise-free linear data
    Gn, _, _ = geo.loop_maps({"S": S, "W": S @ P1n, "M": S @ P1n @ P2n}, ["S", "W", "M"], idx, idx,
                             lambda A, B: geo.ridge(A, B, 0.0))
    assert np.allclose(Gn, np.eye(k), atol=1e-6)


def test_spiral_modes():
    """Iterating g R gives log spirals: rho = g, theta = R's angle."""
    k, g = 6, 0.9
    R = planted_rotation([0.5], k, seed=7)
    modes = geo.spiral_modes(g * R)
    assert abs(modes[0]["theta"] - 0.5) < 1e-9 and abs(modes[0]["rho"] - g) < 1e-9
    assert abs(modes[0]["pitch"] - np.log(g) / 0.5) < 1e-9


def test_noise_floor_shrinks_with_N():
    """Estimation noise alone makes H != I; that floor must fall as words grow."""
    rng = np.random.default_rng(3)
    k, floors = 32, []
    for N in (500, 8000):
        S = rng.standard_normal((N, k))
        R1 = ortho_group.rvs(k, random_state=8)
        Y = {"S": S, "W": S @ R1 + .5 * rng.standard_normal((N, k)),
             "M": S @ R1 + .5 * rng.standard_normal((N, k))}
        idx = np.arange(N)
        H, _, _ = geo.loop_maps(Y, ["S", "W", "M"], idx, idx)
        floors.append(geo.angle_spectrum(H).max())
    assert floors[1] < floors[0] / 2, floors


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
