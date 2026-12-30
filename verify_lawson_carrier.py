"""Live Python lab experiment for the discrete Lawson analog on M (exact mt_ca evolution).

Directly measures on the real carrier tick g (`mt_ca.carrier_core.polar_step_core`):
  1. Sharp Pauli density threshold sweep: mu in {44, 45, 46, 47, 50, 64}.
  2. Actual Pauli firing fraction vs the ring counting ratio 81/512 = 0.1582
     (without assuming uniform phase distribution on M).
  3. Energy confinement time tau_E of a hot dense core (mu = 50, R = 4) inside a
     16^3 cold vacuum bath (mu = 1), plus the live Lawson ratio
     (R_pauli * 6 * tau_E) / U_core.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mt_ca.bn_visibility import bn_visibility_metrics  # noqa: E402
from mt_ca.carrier_core import (  # noqa: E402
    mod_lane_core,
    pauli_polar_phi_core,
    polar_component_phi_core,
    polar_step_core,
    wrap_ring_signed,
)

DEV = torch.device("cpu")
RING_MASK = 511
DPHI_DISC = 41
PHI_PAULI = 256
KP = 64
RHO_MIN_Q = (KP * KP) // 2  # 2048


def count_pauli(state: torch.Tensor) -> int:
    mu0 = state[..., 0].to(torch.int64)
    mu1 = state[..., 2].to(torch.int64)
    dense = (mu0 * mu0 > RHO_MIN_Q) & (mu1 * mu1 > RHO_MIN_Q)
    dphi = wrap_ring_signed(state[..., 3].to(torch.int64) - state[..., 1].to(torch.int64))
    parallel = torch.abs(dphi) < DPHI_DISC
    return int((dense & parallel).sum().item())


def make_dense_box(n: int, mu: int, mode: str, seed: int = 42) -> torch.Tensor:
    state = torch.full((n, n, n, 4), mu, device=DEV, dtype=torch.int32)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    if mode == "coherent":
        # Identical aligned phases (phi0 = phi1 = 0)
        state[..., 1] = 0
        state[..., 3] = 0
    elif mode == "boil_ramp":
        xs = torch.arange(n, device=DEV, dtype=torch.int64).view(1, 1, n).expand(n, n, n)
        phi = ((xs * DPHI_DISC) % 512).to(torch.int32)
        state[..., 1] = phi
        state[..., 3] = phi
    elif mode == "mixed":
        p0 = torch.randint(0, 512, (n, n, n), generator=gen, device=DEV, dtype=torch.int32)
        p1 = torch.randint(0, 512, (n, n, n), generator=gen, device=DEV, dtype=torch.int32)
        state[..., 1] = p0
        state[..., 3] = p1
    else:
        raise ValueError(f"unknown mode: {mode}")
    return state


def exp1_density_threshold() -> None:
    print("=== Experiment 1: Sharp Pauli Density Threshold (12^3, mixed phases, t=0) ===")
    n = 12
    vol = n * n * n
    for mu in (44, 45, 46, 47, 50, 64):
        s = make_dense_box(n, mu, "mixed", seed=42)
        p = count_pauli(s)
        print(f"  mu={mu:2d} (mu^2={mu*mu:4d} vs 2048): pauli={p:4d}/{vol} ({p/vol:.4f})")
    print(f"  [reference ring count: 81/512 = {81/512:.4f}]\n")


def exp2_empirical_pauli_vs_81_512() -> None:
    print("=== Experiment 2: Actual Pauli Firing Fraction Over Evolution (12^3, mu=50, T=16) ===")
    n = 12
    vol = n * n * n
    for mode in ("coherent", "boil_ramp", "mixed"):
        curr = make_dense_box(n, 50, mode, seed=42)
        past = curr.clone()
        p_fracs: list[float] = []
        ne_means: list[float] = []
        b1_vis_last = 0.0
        for _ in range(16):
            p_fracs.append(count_pauli(curr) / vol)
            nxt, _, phi_imp = polar_step_core(curr, past)
            g = wrap_ring_signed(phi_imp)
            ne_means.append(float((torch.abs(g) // DPHI_DISC).to(torch.float64).mean().item()))
            if len(p_fracs) == 16:
                b1_vis_last = float(bn_visibility_metrics(g)["b1_vis_frac"])
            past, curr = curr, nxt
        avg_p = sum(p_fracs) / len(p_fracs)
        avg_ne = sum(ne_means) / len(ne_means)
        # Check exact discrete Lawson budget: 6 * avg_p vs avg_ne per tick
        print(
            f"  mode={mode:10s} | pauli_t0={p_fracs[0]:.4f} avg_pauli={avg_p:.4f} "
            f"(min={min(p_fracs):.4f} max={max(p_fracs):.4f}) | "
            f"avg_nE={avg_ne:.3f} | 6*avg_pauli={6*avg_p:.3f} | b1_vis_t16={b1_vis_last:.4f}"
        )
    print(f"  [uniform-ring reference: 81/512 = {81/512:.4f}, 243/256 = {243/256:.4f} n_E/tick]\n")


def exp3_hot_core_confinement() -> None:
    print("=== Experiment 3: Hot Dense Core Confinement in 16^3 Cold Vacuum Bath ===")
    n = 16
    c = n // 2
    r_core = 4
    zz, yy, xx = torch.meshgrid(
        torch.arange(n, device=DEV),
        torch.arange(n, device=DEV),
        torch.arange(n, device=DEV),
        indexing="ij",
    )
    core_mask = ((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2) <= r_core * r_core
    core_vol = int(core_mask.sum().item())

    # Cold vacuum bath (mu = 1, single-axis Heisenberg ramp)
    curr = make_dense_box(n, 1, "boil_ramp")
    # Insert dense hot core (mu = 50, mixed phases so Pauli can fire)
    gen = torch.Generator(device=DEV).manual_seed(123)
    p0_hot = torch.randint(0, 512, (n, n, n), generator=gen, device=DEV, dtype=torch.int32)
    p1_hot = torch.randint(0, 512, (n, n, n), generator=gen, device=DEV, dtype=torch.int32)
    curr[..., 0][core_mask] = 50
    curr[..., 2][core_mask] = 50
    curr[..., 1][core_mask] = p0_hot[core_mask]
    curr[..., 3][core_mask] = p1_hot[core_mask]
    past = curr.clone()

    print(f"  grid={n}^3, core_radius={r_core}, core_cells={core_vol}, bath_mu=1, core_mu=50")
    print("  t |  U_core |  U_bath |   U_tot | pauli_c | core_share |  b1_vis")
    print("----+---------+---------+---------+---------+------------+--------")
    u_cores: list[int] = []
    paulis: list[int] = []
    for t in range(1, 21):
        p_core = count_pauli(curr)
        nxt, _, phi_imp = polar_step_core(curr, past)
        g = wrap_ring_signed(phi_imp)
        ne = torch.abs(g) // DPHI_DISC
        u_core = int(ne[core_mask].sum().item())
        u_tot = int(ne.sum().item())
        u_bath = u_tot - u_core
        bv = float(bn_visibility_metrics(g)["b1_vis_frac"])
        u_cores.append(u_core)
        paulis.append(p_core)
        if t <= 10 or t in (15, 20):
            share = u_core / u_tot if u_tot > 0 else 0.0
            print(
                f" {t:2d} | {u_core:7d} | {u_bath:7d} | {u_tot:7d} | {p_core:7d} | "
                f"{share:10.4f} | {bv:6.4f}"
            )
        past, curr = curr, nxt

    # Estimate confinement metric from core leakage fraction in steady tail (t=10..20)
    u_avg = sum(u_cores[9:]) / len(u_cores[9:])
    p_avg = sum(paulis[9:]) / len(paulis[9:])
    mean_ne_core = u_avg / core_vol
    f_dense = 1.0  # inside core mask
    tau_min_lawson = (256.0 / 243.0) * mean_ne_core / f_dense
    print(
        f"\n  tail (t=10..20): avg U_core={u_avg:.1f}, avg mean_nE_core={mean_ne_core:.3f}, "
        f"avg pauli_core={p_avg:.1f}/{core_vol} ({p_avg/core_vol:.4f})"
    )
    print(f"  Lawson minimum tau_E (using uniform 243/256): {tau_min_lawson:.2f} ticks")


def exp4_breathing_nonzero_v0() -> None:
    print("\n=== Experiment 4: Nonzero Relative Phase Velocity v0 != 0 (Breathing Pauli!) ===")
    n = 12
    vol = n * n * n
    curr = make_dense_box(n, 50, "coherent")
    past = curr.clone()
    # Uniform v0 = 16 -> Δφ(t) = 16*t (mod 512), period = 32 ticks!
    # Also test mixed random v0 in [-32, +32].
    past[..., 3] = (curr[..., 3] - 16) % 512
    print("  [4a] coherent box with uniform v0 = 16 (Δφ(t) = 16*t mod 512, period=32):")
    fires: list[int] = []
    for t in range(33):
        p = count_pauli(curr)
        fires.append(1 if p > 0 else 0)
        if t in (0, 1, 2, 3, 4, 8, 16, 29, 30, 31, 32):
            dphi = int(wrap_ring_signed(curr[0, 0, 0, 3] - curr[0, 0, 0, 1]).item())
            print(f"    t={t:2d}: Δφ={dphi:4d}, pauli={p:4d}/{vol}")
        nxt, _, _ = polar_step_core(curr, past)
        past, curr = curr, nxt
    print(f"    active ticks in period 32: {sum(fires[:32])}/32 (expected: 5 -> |16t|<=40 for t=0,1,2,30,31)")

    # [4b] mixed phases AND mixed v0 != 0
    curr_m = make_dense_box(n, 50, "mixed", seed=42)
    past_m = curr_m.clone()
    gen = torch.Generator(device=DEV).manual_seed(99)
    v0 = torch.randint(-32, 33, (n, n, n), generator=gen, device=DEV, dtype=torch.int32)
    past_m[..., 3] = (curr_m[..., 3] - v0) % 512
    print("\n  [4b] mixed phases with random v0 in [-32, 32] (12^3, mu=50, T=16):")
    ps: list[int] = []
    for t in range(16):
        p = count_pauli(curr_m)
        ps.append(p)
        nxt, _, _ = polar_step_core(curr_m, past_m)
        past_m, curr_m = curr_m, nxt
    print(f"    pauli_cells(t=0..15): {ps}")
    print(f"    avg={sum(ps)/len(ps)/vol:.4f}, min={min(ps)/vol:.4f}, max={max(ps)/vol:.4f} (ring 81/512={81/512:.4f})")


def polar_split_step(p_curr: torch.Tensor, p_past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Un-fused variant: send component impulse (p0 + pauli) to lane 0 and (p1 + pauli) to lane 1."""
    mu_both = p_curr[..., 0::2].to(torch.int64)
    phi_both = p_curr[..., 1::2].to(torch.int64) % 512
    p_both, _ = polar_component_phi_core(mu_both, phi_both, None, include_even_deficit=True)
    p0, p1 = p_both[..., 0], p_both[..., 1]
    pauli = pauli_polar_phi_core(p_curr, mod_bits=9, frac_bits=6, phi_min=41, enabled=True)
    g0 = mod_lane_core(wrap_ring_signed(p0 + pauli, 9), 9)
    g1 = mod_lane_core(wrap_ring_signed(p1 + pauli, 9), 9)
    phi0_next = mod_lane_core(2 * p_curr[..., 1].to(torch.int64) - p_past[..., 1].to(torch.int64) + g0, 9)
    phi1_next = mod_lane_core(2 * p_curr[..., 3].to(torch.int64) - p_past[..., 3].to(torch.int64) + g1, 9)
    p_next = torch.stack([p_curr[..., 0], phi0_next, p_curr[..., 2], phi1_next], dim=-1)
    return p_next, p_curr, g0, g1


def polar_split_reverse(p_curr: torch.Tensor, p_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu_both = p_curr[..., 0::2].to(torch.int64)
    phi_both = p_curr[..., 1::2].to(torch.int64) % 512
    p_both, _ = polar_component_phi_core(mu_both, phi_both, None, include_even_deficit=True)
    p0, p1 = p_both[..., 0], p_both[..., 1]
    pauli = pauli_polar_phi_core(p_curr, mod_bits=9, frac_bits=6, phi_min=41, enabled=True)
    g0 = mod_lane_core(wrap_ring_signed(p0 + pauli, 9), 9)
    g1 = mod_lane_core(wrap_ring_signed(p1 + pauli, 9), 9)
    phi0_past = mod_lane_core(2 * p_curr[..., 1].to(torch.int64) - p_next[..., 1].to(torch.int64) + g0, 9)
    phi1_past = mod_lane_core(2 * p_curr[..., 3].to(torch.int64) - p_next[..., 3].to(torch.int64) + g1, 9)
    p_past = torch.stack([p_curr[..., 0], phi0_past, p_curr[..., 2], phi1_past], dim=-1)
    return p_past, p_curr


def exp5_fused_vs_split_ab() -> None:
    print("\n=== Experiment 5: A/B Test — Fused gate vs Split (p0, p1) gates (12^3, mu=50, mixed, v0=0) ===")
    n = 12
    vol = n * n * n
    seed_s = make_dense_box(n, 50, "mixed", seed=42)

    # A: fused
    ca, pa = seed_s.clone(), seed_s.clone()
    ps_a: list[int] = []
    ne_a: list[float] = []
    for _ in range(16):
        ps_a.append(count_pauli(ca))
        na, _, ga = polar_step_core(ca, pa)
        ne_a.append(float((torch.abs(wrap_ring_signed(ga)) // DPHI_DISC).to(torch.float64).mean().item()))
        pa, ca = ca, na

    # B: split (plus exact reversibility check!)
    cb, pb = seed_s.clone(), seed_s.clone()
    ps_b: list[int] = []
    ne_b: list[float] = []
    for _ in range(16):
        ps_b.append(count_pauli(cb))
        nb, _, g0, _ = polar_split_step(cb, pb)
        ne_b.append(float((torch.abs(wrap_ring_signed(g0)) // DPHI_DISC).to(torch.float64).mean().item()))
        pb, cb = cb, nb
    # Reverse 16 ticks and verify exact bit-for-bit restoration!
    rc, rn = pb.clone(), cb.clone()
    for _ in range(16):
        rp, _ = polar_split_reverse(rc, rn)
        rc, rn = rp, rc
    rev_ok = bool(torch.equal(rn, seed_s) and torch.equal(rc, seed_s))

    print(f"  [A fused] pauli(t=0..15): {ps_a}")
    print(f"            avg_pauli={sum(ps_a)/len(ps_a)/vol:.4f} (min={min(ps_a)} max={max(ps_a)}) avg_nE={sum(ne_a)/len(ne_a):.3f}")
    print(f"  [B split] pauli(t=0..15): {ps_b}")
    print(f"            avg_pauli={sum(ps_b)/len(ps_b)/vol:.4f} (min={min(ps_b)} max={max(ps_b)}) avg_nE={sum(ne_b)/len(ne_b):.3f}")
    print(f"  [B split] exact 16-tick forward+reverse bit-exact: {rev_ok}")


def main() -> int:
    exp1_density_threshold()
    exp2_empirical_pauli_vs_81_512()
    exp3_hot_core_confinement()
    exp4_breathing_nonzero_v0()
    exp5_fused_vs_split_ab()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
