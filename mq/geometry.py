"""Geometry of a closed loop of J-spaces: Procrustes edges, holonomy, planes,
spirals. Pure numpy/scipy, row-vector convention: a band-a vector y maps to
y @ R_ab in band b.

Holonomy of the loop S -> W -> M -> S:

    H = R_SW @ R_WM @ R_MS          (orthogonal, k x k)

If the three bands were rigidly related (one shared frame), H = I. Its
eigenvalues are e^{+-i theta_j}: the angle a concept is turned by on one lap.
The spectrum of H is gauge invariant: re-expressing every band in another
orthonormal basis conjugates H and leaves the theta_j unchanged
(tr(H) / k is the normalised Wilson loop).

Where the turning comes from: if the bands were exact rotations of each other,
the fitted rotations would compose to I. A non-trivial H needs the
non-rotational part (stretch) of the band-to-band maps, and specifically
stretches that do not commute around the loop. This is the same mechanism as
the Thomas-Wigner rotation (composing non-collinear boosts leaves a rotation).

With the stretch kept (least-squares linear maps instead of rotations),

    G = A_SW @ A_WM @ A_MS = R P   (polar decomposition)

and iterating y -> y @ G follows logarithmic spirals: per lap, each complex
eigenmode lambda = rho e^{i theta} turns by theta and scales by rho.
"""
import numpy as np
from scipy.linalg import schur, polar


# ---------------------------------------------------------------- preprocessing
def unit_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def prep(X):
    """Row-normalise, then centre over words (Murphy & Brostow use centred cosines)."""
    X = unit_rows(np.asarray(X, dtype=np.float64))
    return X - X.mean(0, keepdims=True)


def pooled_basis(Xs, k):
    """Top-k right singular vectors of the stacked bands: one shared k-dim
    subspace of the residual stream (all bands live in the same residual basis)."""
    S = np.concatenate(Xs, 0)
    _, sv, Vt = np.linalg.svd(S, full_matrices=False)
    var = (sv ** 2) / (sv ** 2).sum()
    return Vt[:k].T, float(var[:k].sum())


# ---------------------------------------------------------------- edge maps
def procrustes(A, B):
    """Orthogonal R minimising ||A R - B||_F (may have det -1: a mirror)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def procrustes_so(A, B):
    """Best PROPER rotation (det +1): no mirror allowed."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.ones(U.shape[0])
    D[-1] = np.sign(np.linalg.det(U @ Vt))
    return (U * D) @ Vt


def ridge(A, B, lam=1e-2):
    """Least-squares linear map with ridge, scaled to the data."""
    k = A.shape[1]
    C = A.T @ A
    return np.linalg.solve(C + lam * np.trace(C) / k * np.eye(k), A.T @ B)


def edge_fit(fit, Ya, Yb, train, test):
    """Fit on train rows, report held-out mean cosine of the mapped vectors."""
    R = fit(Ya[train], Yb[train])
    P = unit_rows(Ya[test] @ R)
    cos = float(np.mean(np.sum(P * unit_rows(Yb[test]), 1)))
    return R, cos


def loop_maps(Y, order, train, test, fit=procrustes, shuffle_rng=None):
    """Fit maps along the closed loop order[0] -> order[1] -> ... -> order[0].
    If shuffle_rng is given, the training correspondence of every edge is
    permuted (null: same geometry, no word-to-word matching)."""
    maps, cos = [], []
    n = len(order)
    for a, b in zip(order, order[1:] + order[:1]):
        tr_b = train if shuffle_rng is None else shuffle_rng.permutation(train)
        R = fit(Y[a][train], Y[b][tr_b])
        P = unit_rows(Y[a][test] @ R)
        cos.append(float(np.mean(np.sum(P * unit_rows(Y[b][test]), 1))))
        maps.append(R)
    H = maps[0]
    for R in maps[1:]:
        H = H @ R
    return H, maps, cos


# ---------------------------------------------------------------- planes
def rotation_planes(H):
    """Real Schur form of an orthogonal (or near-orthogonal) H.
    Returns list of (theta, Z_block) sorted by theta descending; Z_block is
    k x 2 for a rotation plane, k x 1 for a fixed (+1) or flipped (-1) axis."""
    T, Z = schur(H, output="real")
    k = H.shape[0]
    planes, i = [], 0
    while i < k:
        if i + 1 < k and abs(T[i + 1, i]) > 1e-10:
            c = 0.5 * (T[i, i] + T[i + 1, i + 1])
            s = np.sqrt(abs(T[i, i + 1] * T[i + 1, i]))
            planes.append((float(np.arctan2(s, c)), Z[:, i:i + 2]))
            i += 2
        else:
            planes.append((0.0 if T[i, i] > 0 else float(np.pi), Z[:, i:i + 1]))
            i += 1
    planes.sort(key=lambda p: -p[0])
    return planes


def angle_spectrum(H):
    """Angles theta in [0, pi], one per eigenvalue (pairs counted twice)."""
    ev = np.linalg.eigvals(H)
    return np.sort(np.abs(np.angle(ev)))[::-1]


def wilson(H):
    return float(np.trace(H) / H.shape[0])


def subspace_overlap(Z1, Z2):
    """Mean squared cosine of principal angles between two subspaces (1 = same)."""
    Q1, _ = np.linalg.qr(Z1)
    Q2, _ = np.linalg.qr(Z2)
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.mean(s ** 2))


def top_plane_basis(planes, m):
    """Stack the first m rotation planes (largest theta) into one k x (2m) basis."""
    blocks = [Z for th, Z in planes if Z.shape[1] == 2][:m]
    return np.concatenate(blocks, 1) if blocks else np.zeros((planes[0][1].shape[0], 0))


# ---------------------------------------------------------------- spirals
def spiral_modes(G):
    """Complex eigenmodes of y -> y @ G: list of dicts with rho (radius ratio
    per lap), theta (angle per lap) and pitch = ln(rho)/theta (log spiral
    r = r0 exp(pitch * phi))."""
    ev = np.linalg.eigvals(G)
    modes = []
    for lam in ev:
        rho, th = float(abs(lam)), float(abs(np.angle(lam)))
        if np.angle(lam) < 0:
            continue
        modes.append({"rho": rho, "theta": th,
                      "pitch": (np.log(rho) / th) if th > 1e-9 and rho > 0 else None})
    modes.sort(key=lambda m: -m["theta"])
    return modes


def polar_split(G):
    """G = R P: R orthogonal (the turn), P symmetric PSD (the stretch).
    Returns R, P and the fraction of G's Frobenius 'energy' that is not rotation."""
    R, P = polar(G, side="right")
    I = np.eye(G.shape[0])
    s = np.linalg.norm(P, "fro")
    stretch = float(np.linalg.norm(P - (np.trace(P) / G.shape[0]) * I, "fro") / (s + 1e-12))
    return R, P, stretch


def walk(y0, G, laps):
    out = [y0]
    for _ in range(laps):
        out.append(out[-1] @ G)
    return np.stack(out)


def nearest(Yref, words, y, n=3, exclude=None):
    c = unit_rows(Yref) @ (y / (np.linalg.norm(y) + 1e-12))
    if exclude is not None:
        c[exclude] = -np.inf
    idx = np.argsort(-c)[:n]
    return [(words[i], float(c[i])) for i in idx]


def plane_energy(Y, planes, m):
    """Fraction of each word's (unit) vector lying in the top-m rotation planes."""
    B = top_plane_basis(planes, m)
    U = unit_rows(Y)
    return np.sum((U @ B) ** 2, 1)


def lap_turn(Y, H):
    """Angle (radians) each word is turned by one lap of H."""
    U = unit_rows(Y)
    c = np.clip(np.sum(unit_rows(U @ H) * U, 1), -1, 1)
    return np.arccos(c)


# ---------------------------------------------------------------- CKA
def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    K, L = X @ X.T, Y @ Y.T
    return float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L) + 1e-12))
