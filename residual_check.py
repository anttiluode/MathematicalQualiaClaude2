"""Post-hoc check of P18/P19 (not pre-registered): is the identifying information in the change
just 'each word settles toward its own position'? For every depth step, fit ONE shared ridge map
per model, D_w(d) ~ S_w(d) M_d (+ S_w(d+1) variant), across all words; identify words across
models from the residual R_w(d) = D_w(d) - prediction, i.e. the part of each word's change that no
common position-driven rule explains. Also a stricter variant that predicts each step from the
word's WHOLE position path (all 12 depths) - then the residual cannot be position at any depth."""
import os
from itertools import permutations
import numpy as np
from identify import TAGS, z, ranks


def ridge_resid(X, Y, lam):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return Yc - Xc @ W


def main(root="runs", lam=10.0):
    Z = {t: np.load(os.path.join(root, t, "fingerprints.npz"))["S"].astype(np.float32) for t in TAGS}
    n = Z[TAGS[0]].shape[0]
    F = {}
    for t, S in Z.items():
        D = np.diff(S, axis=1)
        r_local = np.stack([ridge_resid(S[:, d], D[:, d], lam) for d in range(D.shape[1])], 1)
        P = S.reshape(n, -1)                       # whole position path, 3072 dims
        P = P @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2][:512].T   # top 512 PCs of the path
        r_path = np.stack([ridge_resid(P, D[:, d], lam) for d in range(D.shape[1])], 1)
        F[t] = {"residual | own position at that depth": z(r_local.reshape(n, -1)),
                "residual | whole position path (512 PCs)": z(r_path.reshape(n, -1))}
        for k, v in F[t].items():
            pass
    lines = [f"Post-hoc residual check (ridge lambda {lam}); random top-1 {100 / n:.3f}%"]
    kinds = list(F[TAGS[0]])
    for A, B in permutations(TAGS, 2):
        row = []
        for k in kinds:
            r = ranks(F[A][k], F[B][k])
            row.append(f"{k}: top1 {(r == 1).mean() * 100:5.1f}%  top10 {(r <= 10).mean() * 100:5.1f}%  median rank {int(np.median(r))}")
        lines.append(f"  {A} -> {B}\n      " + "\n      ".join(row))
    # how much of the change variance does position explain?
    for t, S in Z.items():
        D = np.diff(S, axis=1)
        tot = ((D - D.mean(0)) ** 2).sum()
        res = sum(((ridge_resid(S[:, d], D[:, d], lam)) ** 2).sum() for d in range(D.shape[1]))
        lines.append(f"  {t}: own position at each depth explains {100 * (1 - res / tot):.0f}% of the change variance")
    print("\n".join(lines))
    open(os.path.join(root, "identify_residual.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
