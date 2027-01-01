"""Live verification of `pauli_edge_flux_step_q_nocap` (ZERO cap, clamp, or mod W)
matching `lean/Constructive/PauliTransport.lean`.

Tests on the two canonical seeds:
  1. IV(3) = 263 (16^3, T = 64 ticks)
  2. birth_impulse (16^3, center mu = K_P = 64 -> q = 4096, T = 32 ticks)
"""
from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mt_ca.carrier_core import (  # noqa: E402
    isqrt_int64,
    mod_lane_core,
    pauli_edge_flux_step_q_nocap,
    polar_phi_pair_core,
    universe_iv_carrier_3d,
    wrap_ring_signed,
)

DEV = torch.device("cpu")
Q_MAX = 4096
RHO_MIN_Q = 2048
DPHI_DISC = 41


def run_seed(name: str, p0_init: torch.Tensor, q0_init: torch.Tensor, q1_init: torch.Tensor, ticks: int) -> None:
    p_curr = p0_init.clone()
    p_past = p0_init.clone()
    q0 = q0_init.clone()
    q1 = q1_init.clone()
    s0_init = int(q0.sum().item())
    s1_init = int(q1.sum().item())
    max_err = 0
    min_q = 10**9
    max_q = 0

    print(f"\n=== {name} (sum_q0={s0_init}, sum_q1={s1_init}, T={ticks}) ===")
    print("  t  | min_q | max_q | max_mu | dense | pauli | q_err | sum_nE0")
    print("-----+-------+-------+--------+-------+-------+-------+--------")
    for t in range(1, ticks + 1):
        mu0 = isqrt_int64(q0).to(torch.int32)
        mu1 = isqrt_int64(q1).to(torch.int32)
        p_curr[..., 0] = mu0
        p_curr[..., 2] = mu1
        g0, g1 = polar_phi_pair_core(p_curr)
        phi0_next = mod_lane_core(2 * p_curr[..., 1].to(torch.int64) - p_past[..., 1].to(torch.int64) + g0.to(torch.int64), 9)
        phi1_next = mod_lane_core(2 * p_curr[..., 3].to(torch.int64) - p_past[..., 3].to(torch.int64) + g1.to(torch.int64), 9)
        p_next = torch.stack([mu0, phi0_next, mu1, phi1_next], dim=-1)
        q0, _ = pauli_edge_flux_step_q_nocap(q0, phi0_next)
        q1, _ = pauli_edge_flux_step_q_nocap(q1, phi1_next)
        p_past, p_curr = p_curr, p_next

        err = abs(int(q0.sum().item()) - s0_init) + abs(int(q1.sum().item()) - s1_init)
        max_err = max(max_err, err)
        lo = min(int(q0.min().item()), int(q1.min().item()))
        hi = max(int(q0.max().item()), int(q1.max().item()))
        min_q = min(min_q, lo)
        max_q = max(max_q, hi)
        if t in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64) or t == ticks:
            dense = (q0 > RHO_MIN_Q) & (q1 > RHO_MIN_Q)
            dphi = wrap_ring_signed(phi1_next.to(torch.int64) - phi0_next.to(torch.int64), 9)
            pauli = dense & (torch.abs(dphi) < DPHI_DISC)
            ne0 = int((torch.abs(wrap_ring_signed(g0, 9)) // DPHI_DISC).sum().item())
            print(f"  {t:2d} | {lo:5d} | {hi:5d} | {int(isqrt_int64(torch.tensor(hi)).item()):6d} | "
                  f"{int(dense.sum().item()):5d} | {int(pauli.sum().item()):5d} | {err:5d} | {ne0:7d}")

    print(f"  AUDIT: A3(max_err==0)={max_err==0} (max_err={max_err}), "
          f"A5(min_q>=1)={min_q>=1} (min_q={min_q}), "
          f"A7(max_q<=4096)={max_q<=Q_MAX} (max_q={max_q})")


def main() -> int:
    n = 16
    iv = universe_iv_carrier_3d(n, n, n, device=DEV)
    q0_iv = iv[..., 0].to(torch.int64) ** 2
    q1_iv = iv[..., 2].to(torch.int64) ** 2
    run_seed("IV(3)=263 (16^3, nocap)", iv, q0_iv, q1_iv, ticks=64)

    # birth_impulse: isotropic vacuum iso_mod2_20 + center mu=64, +Q_square=128
    zz, yy, xx = torch.meshgrid(
        torch.arange(n, device=DEV),
        torch.arange(n, device=DEV),
        torch.arange(n, device=DEV),
        indexing="ij",
    )
    phi_bg = (20 * ((xx & 1) + (yy & 1) + (zz & 1))) % 512
    bi = torch.stack([
        torch.ones_like(phi_bg, dtype=torch.int32),
        phi_bg.to(torch.int32),
        torch.ones_like(phi_bg, dtype=torch.int32),
        phi_bg.to(torch.int32),
    ], dim=-1)
    c = n // 2
    bi[c, c, c, 0] = 64
    bi[c, c, c, 2] = 64
    bi[c, c, c, 1] = (bi[c, c, c, 1] + 128) % 512
    bi[c, c, c, 3] = (bi[c, c, c, 3] + 128) % 512
    q0_bi = bi[..., 0].to(torch.int64) ** 2
    q1_bi = bi[..., 2].to(torch.int64) ** 2
    run_seed("birth_impulse (16^3, center q=4096, nocap)", bi, q0_bi, q1_bi, ticks=32)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
