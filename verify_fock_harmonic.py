"""Numerical experiment testing Fock (1955) §§ 8, 93 & Appendix A on O_2(3) (FCC).

Checks three exact properties on the canonical 12-neighbor O_2(3) lattice:
  Exp 1 (Flat vacuum, eps = 0):
    Exact zero first-derivative drift (sum d_j = 0), isotropic second moment
    (sum d_i d_j = 8 delta_ij), and L(x_alpha) == 0 (Fock 93.04-93.05, 93.25).
  Exp 2 (Appendix A condition (b') — wavefront isotropy vs |k| and B_N):
    Relative phase-velocity anisotropy across [1,0,0], [1,1,0], [1,1,1] for
    omega^2(k) ~ 1 - K_hat(k), plus B_N spectral suppression of the anisotropic tail.
  Exp 3 (§ 93 on a deformed lattice rho(r) = 1 + eps * cos(q * r)):
    Harmonic residual L_w(x_alpha) (exact Christoffel / first-derivative drift!)
    vs deformation amplitude eps, and explicit harmonic coordinate repair
    x'_alpha = x_alpha + lambda_alpha solving L_w(x'_alpha) = 0 on the discrete grid.
"""
from __future__ import annotations

import math
import numpy as np

O2_OFFSETS = np.array([
    (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
    (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
    (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
], dtype=np.int64)


def k_hat(kx: np.ndarray, ky: np.ndarray, kz: np.ndarray) -> np.ndarray:
    return (np.cos(kx) * np.cos(ky) + np.cos(kx) * np.cos(kz) + np.cos(ky) * np.cos(kz)) / 3.0


def apply_k(field: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(field, dtype=np.float64)
    for dx, dy, dz in O2_OFFSETS:
        acc += np.roll(field, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
    return acc / 12.0


def apply_bn(field: np.ndarray, n: int) -> np.ndarray:
    out = field.astype(np.float64, copy=True)
    for _ in range(2 * n):
        out = apply_k(out)
    return out


def apply_lw_periodic_plus_linear(rho: np.ndarray, alpha: int, lam: np.ndarray) -> np.ndarray:
    """Apply divergence-form weighted FCC Laplacian to x_alpha + lam(x).

    Using x_alpha(x + d) - x_alpha(x) = d_alpha directly avoids periodic wrap seams.
    """
    acc = np.zeros_like(rho, dtype=np.float64)
    for dx, dy, dz in O2_OFFSETS:
        d = (dx, dy, dz)
        rho_n = np.roll(rho, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
        lam_n = np.roll(lam, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
        w = 0.5 * (rho + rho_n)
        acc += w * (float(d[alpha]) + (lam_n - lam))
    return acc / 12.0


def exp1_flat_moments() -> None:
    print("=== EXP 1: Flat O_2(3) moments & Fock (93.04-93.05, 93.25) ===")
    m1 = O2_OFFSETS.sum(axis=0)
    m2 = O2_OFFSETS.T @ O2_OFFSETS
    m4_1111 = int((O2_OFFSETS[:, 0] ** 4).sum())
    m4_1122 = int(((O2_OFFSETS[:, 0] ** 2) * (O2_OFFSETS[:, 1] ** 2)).sum())
    print(f"1st moment sum(d_i)         : {m1.tolist()}  (exact 0 => no 1st-deriv drift)")
    print(f"2nd moment sum(d_i d_j)     : {m2.tolist()}  (exact 8 * I_3 => isotropic wave eq)")
    print(f"4th moment sum(d_x^4)       : {m4_1111}, sum(d_x^2 d_y^2): {m4_1122}")
    print(f"  (isotropic 4th moment would satisfy m4_1111 = 3 * m4_1122 = {3 * m4_1122}; deficit = {m4_1111 - 3 * m4_1122})")
    assert np.all(m1 == 0)
    assert np.array_equal(m2, 8 * np.eye(3, dtype=np.int64))
    rho1 = np.ones((16, 16, 16), dtype=np.float64)
    lam0 = np.zeros_like(rho1)
    max_res = max(float(np.max(np.abs(apply_lw_periodic_plus_linear(rho1, a, lam0)))) for a in range(3))
    print(f"max |L_flat(x_alpha)|       : {max_res:.3e}  (exact 0)")
    assert max_res == 0.0


def exp2_wavefront_isotropy() -> None:
    print("\n=== EXP 2: Fock Appendix A (b') — wavefront isotropy c(k) & B_N ===")
    dirs = {
        "[100]": np.array([1.0, 0.0, 0.0]),
        "[110]": np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        "[111]": np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    }
    # Normalize omega^2 = 3 * (1 - K_hat(k)) so that c(k -> 0) = 1.0
    print(f"{'|k|':>6}  {'c[100]':>8}  {'c[110]':>8}  {'c[111]':>8}  {'aniso%':>8}  {'K_hat[100]^2':>12}  {'(B_4)[100]':>10}")
    for kmag in [0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0]:
        cs = {}
        kvals = {}
        for name, u in dirs.items():
            kx, ky, kz = u * kmag
            kh = float(k_hat(kx, ky, kz))
            w = math.sqrt(max(0.0, 3.0 * (1.0 - kh)))
            cs[name] = w / kmag
            kvals[name] = kh
        vals = list(cs.values())
        aniso = 100.0 * (max(vals) - min(vals)) / (sum(vals) / 3.0)
        b1_100 = kvals["[100]"] ** 2
        b4_100 = kvals["[100]"] ** 8
        print(f"{kmag:6.2f}  {cs['[100]']:8.5f}  {cs['[110]']:8.5f}  {cs['[111]']:8.5f}  {aniso:7.4f}%  {b1_100:12.6f}  {b4_100:10.6f}")
    # Check O(|k|^2) scaling of anisotropy between |k|=0.1 and |k|=0.2
    def aniso_at(kmag: float) -> float:
        vals = []
        for u in dirs.values():
            kh = float(k_hat(*(u * kmag)))
            vals.append(math.sqrt(max(0.0, 3.0 * (1.0 - kh))) / kmag)
        return (max(vals) - min(vals)) / (sum(vals) / 3.0)
    ratio = aniso_at(0.2) / aniso_at(0.1)
    print(f"aniso(0.2) / aniso(0.1)     : {ratio:.3f}  (exact O(|k|^2) predicts ~4.000)")


def exp3_deformed_harmonic_repair() -> None:
    print("\n=== EXP 3: Fock § 93 — deformed O_2(3) harmonic residual & coordinate repair ===")
    L = 16
    x = np.arange(L, dtype=np.float64)
    X, _, _ = np.meshgrid(x, x, x, indexing="ij")
    q = 2.0 * math.pi / L
    # Exact 1D harmonic perturbation along x so we can inspect residual and solve cleanly
    print(f"{'eps':>6}  {'raw max|Lw(x)|':>14}  {'B1 max|Lw(x)|':>14}  {'B4 max|Lw(x)|':>14}  {'repaired max|Lw(x+lam)|':>23}  {'max|lam|':>10}")
    for eps in [0.0, 0.01, 0.05, 0.1, 0.2, 0.4]:
        rho = 1.0 + eps * np.cos(q * X)
        lam0 = np.zeros_like(rho)
        res_raw = apply_lw_periodic_plus_linear(rho, 0, lam0)
        res_b1 = apply_bn(res_raw, 1)
        res_b4 = apply_bn(res_raw, 4)

        # Solve L_w(x + lam) = 0 iteratively (Jacobi/damped Richardson on periodic 1D slice)
        # Diagonal weight of L_w at site i is D(i) = (1/12) * sum_d w(i, i+d)
        diag_w = np.zeros_like(rho)
        for dx, dy, dz in O2_OFFSETS:
            diag_w += 0.5 * (rho + np.roll(rho, shift=(-dx, -dy, -dz), axis=(0, 1, 2)))
        diag_w /= 12.0

        lam = np.zeros_like(rho)
        if eps > 0.0:
            for _ in range(400):
                r = apply_lw_periodic_plus_linear(rho, 0, lam)
                lam += 0.8 * r / diag_w
                lam -= lam.mean()
        res_rep = apply_lw_periodic_plus_linear(rho, 0, lam)
        print(
            f"{eps:6.2f}  {np.max(np.abs(res_raw)):14.6e}  {np.max(np.abs(res_b1)):14.6e}  "
            f"{np.max(np.abs(res_b4)):14.6e}  {np.max(np.abs(res_rep)):23.6e}  {np.max(np.abs(lam)):10.6f}"
        )


if __name__ == "__main__":
    exp1_flat_moments()
    exp2_wavefront_isotropy()
    exp3_deformed_harmonic_repair()
