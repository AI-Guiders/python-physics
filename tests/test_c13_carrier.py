"""Verification suite for the pure M-layer 13-channel cuboctahedral ray carrier (`mt_ca/c13_carrier.py`).

Covers:
1. Exact axioms A1, A3, A5, A7, A12, A13, A14 (conservation, 2 ≤ ρ_q ≤ 4096 without clamps,
   multi-tick bit-exact reversibility g⁻ᵀ(gᵀ(Ψ)) == Ψ, U(1)/Parity/Wigner-T symmetries,
   and exact stationarity of isotropic `iso_mod2_20` vacuum).
2. Directional wavepacket transport: +k packet moves in +k, C-conjugate -k packet moves in -k.
3. 3D spinor vortex topological persistence on `iso_mod2_20` (pure M-native integer L1 atan2 & winding,
   zero floats/pi/sqrt).
4. Root-free SU(2)-invariant two-fermion Pauli bounce inside 2048 < ρ_q ≤ 4096 across z-basis,
   transverse x-basis, and oblique Bloch basis (beta=73, chi=41) vs antiparallel spin-singlet
   coexistence up to full ceiling ρ_q = 4096.
5. Genuine mass transport & bit-exact reversibility on `IV(3) = 263`.
"""

from __future__ import annotations

import torch

from mt_ca.c13_carrier import (
    CELL_MAX_Q,
    RAY_MAX_Q,
    REST_FLOOR_Q,
    REST_MAX_Q,
    atan2_l1_ring_int,
    c13_billiard_pair_step,
    c13_collide_forward,
    c13_collide_reverse,
    c13_node_geom_gate,
    c13_node_phases_int,
    c13_node_rho_q,
    c13_node_spin_vec,
    c13_pauli_predicate,
    c13_slot_spin_vec,
    c13_step_forward,
    c13_step_reverse,
    c13_universe_iv263_3d,
    c13_vacuum_boil_3d,
    ring_contour_winding_2d_int,
)
from mt_ca.laplacian import _FCC_OFFSETS


def _assert_legal_c13_bounds(state: torch.Tensor) -> None:
    q_rest = state[..., 0, 0]
    q_rays = state[..., 1:13, 0]
    rho = c13_node_rho_q(state)
    assert int(q_rest.min().item()) >= REST_FLOOR_Q
    assert int(q_rest.max().item()) <= REST_MAX_Q
    assert int(q_rays.min().item()) >= 0
    assert int(q_rays.max().item()) <= RAY_MAX_Q
    assert int(rho.min().item()) >= REST_FLOOR_Q
    assert int(rho.max().item()) <= CELL_MAX_Q


def test_c13_iso_vacuum_exact_stationarity_and_reversibility() -> None:
    st0 = c13_vacuum_boil_3d(12, 12, 12)
    rho0 = c13_node_rho_q(st0)
    assert bool((rho0 == 2).all())

    st = st0.clone()
    for _ in range(8):
        st = c13_step_forward(st)
        _assert_legal_c13_bounds(st)
        assert bool((c13_node_rho_q(st) == 2).all())
        assert bool((c13_node_geom_gate(st) == 0).all())
        assert not bool(c13_pauli_predicate(st).any())

    for _ in range(8):
        st = c13_step_reverse(st)
    assert torch.equal(st, st0)


def test_c13_billiard_pair_symmetries_u1_parity_wigner_t_and_wall_bounce() -> None:
    # Active wall-reflecting pair (q1 = 250, q2 = 20, s = 270 > 256) across all 512 relative phases
    p = torch.arange(512, dtype=torch.int64)
    s1 = torch.stack(
        [
            torch.full_like(p, 250),
            torch.zeros_like(p),
            torch.full_like(p, 37),
            torch.full_like(p, 15),
        ],
        dim=-1,
    )
    s2 = torch.stack(
        [
            torch.full_like(p, 20),
            torch.full_like(p, 128),
            p,
            torch.full_like(p, 99),
        ],
        dim=-1,
    )

    fwd1, fwd2 = c13_billiard_pair_step(s1, s2, reverse=False)
    assert bool(((fwd1[..., 0] + fwd2[..., 0]) == 270).all())
    assert int(fwd1[..., 0].min().item()) >= 0 and int(fwd1[..., 0].max().item()) <= RAY_MAX_Q
    assert int(fwd2[..., 0].min().item()) >= 0 and int(fwd2[..., 0].max().item()) <= RAY_MAX_Q

    # Exact A13 roundtrip
    rev1, rev2 = c13_billiard_pair_step(fwd1, fwd2, reverse=True)
    assert torch.equal(rev1, s1)
    assert torch.equal(rev2, s2)

    # Exact Spatial Parity P: swap(s1, s2) -> swap(fwd1, fwd2)
    par1, par2 = c13_billiard_pair_step(s2, s1, reverse=False)
    assert torch.equal(par1, fwd2)
    assert torch.equal(par2, fwd1)

    # Exact Global U(1) shift invariance
    c_shift = 173
    s1_u1 = s1.clone()
    s2_u1 = s2.clone()
    s1_u1[..., 2] = (s1[..., 2] + c_shift) % 512
    s2_u1[..., 2] = (s2[..., 2] + c_shift) % 512
    u1_1, u1_2 = c13_billiard_pair_step(s1_u1, s2_u1, reverse=False)
    assert torch.equal(u1_1[..., 0], fwd1[..., 0])
    assert torch.equal(u1_2[..., 0], fwd2[..., 0])
    assert torch.equal(u1_1[..., 2], (fwd1[..., 2] + c_shift) % 512)
    assert torch.equal(u1_2[..., 2], (fwd2[..., 2] + c_shift) % 512)

    # Exact Wigner Time-Reversal: C(B(s)) == B⁻¹(C(s))
    c1 = s1.clone()
    c2 = s2.clone()
    c1[..., 2] = (-s1[..., 2]) % 512
    c2[..., 2] = (-s2[..., 2]) % 512
    wig1, wig2 = c13_billiard_pair_step(c1, c2, reverse=False)
    inv1, inv2 = c13_billiard_pair_step(s1, s2, reverse=True)
    assert torch.equal(wig1[..., 0], inv1[..., 0])
    assert torch.equal(wig2[..., 0], inv2[..., 0])
    assert torch.equal(wig1[..., 2], (-inv1[..., 2]) % 512)
    assert torch.equal(wig2[..., 2], (-inv2[..., 2]) % 512)


def test_c13_bloch_spin_norm_invariance_and_pauli_singlet_vs_triplet_all_axes() -> None:
    # 1. All 257 meridian angles x 512 azimuthal angles have exact L1 spin norm 128² = 16384 for q = 1
    betas = torch.arange(257, dtype=torch.int64).unsqueeze(1).expand(257, 512)
    chis = torch.arange(512, dtype=torch.int64).unsqueeze(0).expand(257, 512)
    ones = torch.ones_like(betas)
    zeros = torch.zeros_like(betas)
    slot = torch.stack([ones, betas, zeros, chis], dim=-1)
    s_vec = c13_slot_spin_vec(slot)
    assert bool((s_vec.abs().sum(dim=-1) == 16384).all())

    # Antipodal partner (256 - beta, (chi + 256) % 512) cancels spin vector identically across ALL 131,584 angles
    anti = torch.stack([ones, 256 - betas, zeros, (chis + 256) % 512], dim=-1)
    assert bool(((s_vec + c13_slot_spin_vec(anti)) == 0).all())

    # 2. Parallel triplet collision (ρ_q = 2304 > 2048) triggers Pauli bounce in z-basis, x-basis, AND oblique (73, 41)
    for beta_val, chi_val in ((0, 0), (256, 0), (128, 0), (73, 41)):
        node = torch.zeros((1, 1, 1, 13, 4), dtype=torch.int64)
        node[..., 0:9, 0] = 256  # rest + 8 rays -> 9 * 256 = 2304 > 2048
        node[..., :, 1] = beta_val
        node[..., :, 3] = chi_val
        assert int(c13_node_rho_q(node).item()) == 2304
        assert bool(c13_pauli_predicate(node).item()) is True

        # Collide bounces ray 0 (q=256) into opposite ray 3 (slot 4) and shifts phase by +256
        node_single_ray = torch.zeros((1, 1, 1, 13, 4), dtype=torch.int64)
        node_single_ray[..., 0, 0] = 1024
        node_single_ray[..., 1, 0] = 256  # ray 0 (+1,+1,0)
        node_single_ray[..., 2, 0] = 256
        node_single_ray[..., 5, 0] = 256
        node_single_ray[..., 6, 0] = 256
        node_single_ray[..., 9, 0] = 256  # total = 1024 + 5*256 = 2304 > 2048, ray 3 (slot 4) is 0!
        node_single_ray[..., :, 1] = beta_val
        node_single_ray[..., :, 3] = chi_val

        stepped = c13_collide_forward(node_single_ray)
        assert int(stepped[..., 1, 0].item()) == 0
        assert int(stepped[..., 4, 0].item()) == 256  # bounced into opposite ray!
        assert int(stepped[..., 4, 2].item()) == 256  # +π Pauli phase shift!
        assert torch.equal(c13_collide_reverse(stepped), node_single_ray)

    # 3. Antiparallel spin-singlet at FULL Planck ceiling ρ_q = 4096 does NOT trigger Pauli bounce!
    singlet_max = torch.zeros((1, 1, 1, 13, 4), dtype=torch.int64)
    singlet_max[..., 0, :] = torch.tensor([1024, 73, 0, 41])  # 1024 along oblique (73, 41)
    for m in range(1, 5):
        singlet_max[..., m, :] = torch.tensor([256, 256 - 73, 0, (41 + 256) % 512])  # 1024 antipodal!
    for m in range(5, 9):
        singlet_max[..., m, :] = torch.tensor([256, 0, 0, 0])  # 1024 along +z
    for m in range(9, 13):
        singlet_max[..., m, :] = torch.tensor([256, 256, 0, 256])  # 1024 along -z

    assert int(c13_node_rho_q(singlet_max).item()) == CELL_MAX_Q == 4096
    assert bool((c13_node_spin_vec(singlet_max) == 0).all())
    assert bool(c13_pauli_predicate(singlet_max).item()) is False
    assert torch.equal(c13_collide_reverse(c13_collide_forward(singlet_max)), singlet_max)


def test_c13_directional_wavepacket_drift_plus_k_vs_minus_k() -> None:
    """A localized wavepacket with phase gradient +k_x drifts toward +x; C-conjugate (-k_x) drifts toward -x."""
    L = 20
    c0 = L // 2
    zz, yy, xx = torch.meshgrid(
        torch.arange(L, dtype=torch.int64),
        torch.arange(L, dtype=torch.int64),
        torch.arange(L, dtype=torch.int64),
        indexing="ij",
    )
    r2 = (zz - c0) ** 2 + (yy - c0) ** 2 + (xx - c0) ** 2
    in_pkt = r2 <= 9  # radius 3 packet

    def run_packet(kx_ticks_per_step: int) -> tuple[float, torch.Tensor, torch.Tensor]:
        st0 = torch.zeros((L, L, L, 13, 4), dtype=torch.int64)
        st0[..., 0, 0] = REST_FLOOR_Q
        # Load symmetric initial ray shells (20 quanta on every ray inside packet)
        st0[..., 1:13, 0] = torch.where(in_pkt.unsqueeze(-1), torch.full((L, L, L, 12), 20), 0)
        st0[..., :, 1] = 128
        phi_plane = (kx_ticks_per_step * (xx - c0)) % 512
        st0[..., :, 2] = phi_plane.unsqueeze(-1)

        mass0 = int(c13_node_rho_q(st0).sum().item())
        st = st0.clone()
        for _ in range(5):
            st = c13_step_forward(st)
            _assert_legal_c13_bounds(st)
            assert int(c13_node_rho_q(st).sum().item()) == mass0

        excess = (c13_node_rho_q(st) - REST_FLOOR_Q).to(torch.float64)
        com_x = float(((xx.to(torch.float64) - c0) * excess).sum().item() / excess.sum().item())
        return com_x, st0, st

    # Gradient of 32 ticks/step -> central difference Δφ = 2 * 32 = 64 ≥ 41 along x-bearing rays!
    com_plus, st0_p, st_p = run_packet(+32)
    com_minus, st0_m, st_m = run_packet(-32)

    assert com_plus > 0.35, f"Expected +x drift for +k, got {com_plus}"
    assert com_minus < -0.35, f"Expected -x drift for -k, got {com_minus}"
    # Under Spatial Parity P (x -> -x and dx -> -dx ray reflection), +k maps to -k with 0.0 error;
    # under pure phase negation without P, even-holonomy breather offset produces < 1% sub-tick difference.
    assert abs(com_plus + com_minus) < 0.02, f"Expected opposite drift, got {com_plus} vs {com_minus}"

    # Verify exact 0.000000000000 Spatial Parity P antisymmetry (x - c0 -> -(x - c0) + ray reflection)
    st0_par = torch.zeros_like(st0_p)
    # Mirror spatial grid around c0: index i -> (2*c0 - i) % L
    idx_mirror = torch.tensor([(2 * c0 - i) % L for i in range(L)], dtype=torch.int64)
    st0_grid_mir = st0_p[idx_mirror][:, idx_mirror][:, :, idx_mirror]
    st0_par[..., 0, :] = st0_grid_mir[..., 0, :]
    for k, (dz, dy, dx) in enumerate(_FCC_OFFSETS):
        k_opp = k ^ 3
        st0_par[..., 1 + k_opp, :] = st0_grid_mir[..., 1 + k, :]
    st_par = st0_par.clone()
    for _ in range(5):
        st_par = c13_step_forward(st_par)
    excess_par = (c13_node_rho_q(st_par) - REST_FLOOR_Q).to(torch.float64)
    com_par = float(((xx.to(torch.float64) - c0) * excess_par).sum().item() / excess_par.sum().item())
    assert abs(com_plus + com_par) < 1e-12, f"Spatial Parity P broken: {com_plus} vs {com_par}"

    # Verify bit-exact 5-tick time-reversal back to t = 0
    rec_p = st_p.clone()
    for _ in range(5):
        rec_p = c13_step_reverse(rec_p)
    assert torch.equal(rec_p, st0_p)


def test_c13_3d_spinor_vortex_persistence_on_iso_mod2_20() -> None:
    """3D planted spinor vortex on isotropic `iso_mod2_20` preserves topological winding |w| == 1
    and bit-exact reversibility using strictly M-native root-free integer L1 atan2 and contour winding.
    """
    L = 36
    c0 = L // 2
    st0 = c13_vacuum_boil_3d(L, L, L)
    zz, yy, xx = torch.meshgrid(
        torch.arange(L, dtype=torch.int64),
        torch.arange(L, dtype=torch.int64),
        torch.arange(L, dtype=torch.int64),
        indexing="ij",
    )
    dy = yy - c0
    dx = xx - c0
    dz = zz - c0
    r2_cyl = dy * dy + dx * dx
    in_core = (r2_cyl <= 25) & (dz.abs() <= 5)

    # Seam-free Bloch skyrmion-vortex meridian profile: beta = 128 inside core, tapering to 0 (|↑⟩) outside
    beta_prof = torch.clamp(256 - 16 * torch.clamp(dy.abs() + dx.abs(), min=8), min=0, max=128)
    theta_ring = atan2_l1_ring_int(dy, dx)
    st0[..., 0, 0] = torch.where(in_core, torch.full_like(zz, 146), st0[..., 0, 0])  # 2 + 12*12
    st0[..., :, 1] = beta_prof.unsqueeze(-1)
    st0[..., :, 3] = theta_ring.unsqueeze(-1)

    _, _, chi0 = c13_node_phases_int(st0)
    w_init = ring_contour_winding_2d_int(chi0[c0], c0, c0, radius=3)
    assert w_init == 1

    mass0 = int(c13_node_rho_q(st0).sum().item())
    st = st0.clone()
    for _ in range(16):
        st = c13_step_forward(st)
        _assert_legal_c13_bounds(st)
        assert int(c13_node_rho_q(st).sum().item()) == mass0

    _, _, chi_late = c13_node_phases_int(st)
    w_late = ring_contour_winding_2d_int(chi_late[c0], c0, c0, radius=3)
    assert w_late == 1, f"Spinor vortex shredded: expected winding +1, got {w_late}"

    for _ in range(16):
        st = c13_step_reverse(st)
    assert torch.equal(st, st0)


def test_c13_iv263_genuine_mass_transport_and_multi_tick_reversibility() -> None:
    """On Ψ⁰ = IV(3) = 263, C_13 genuinely transports density ρ_q out of the r ≤ 6 ball while
    holding A3 (exact integer mass), A5 (ρ_q ≥ 2), A7 (ρ_q ≤ 4096), and A13 (bit-exact reverse).
    """
    L = 20
    st0 = c13_universe_iv263_3d(L, L, L)
    rho0 = c13_node_rho_q(st0)
    total_mass0 = int(rho0.sum().item())
    excited_sites0 = int((rho0 > 2).sum().item())

    st = st0.clone()
    for _ in range(8):
        st = c13_step_forward(st)
        _assert_legal_c13_bounds(st)
        assert int(c13_node_rho_q(st).sum().item()) == total_mass0

    rho8 = c13_node_rho_q(st)
    # Genuine ρ_q transport: density profile has expanded beyond the initial r ≤ 6 ball!
    assert not torch.equal(rho8, rho0)
    assert int((rho8 > 2).sum().item()) > excited_sites0

    for _ in range(8):
        st = c13_step_reverse(st)
    assert torch.equal(st, st0)


def test_c13_lean4_theorem_c13_7_bit_exact_parity() -> None:
    """Bit-for-bit parity against `c13_vacuum_stationarity_iv263_emission_and_pauli_singlet_triplet`
    in `lean/MtCarrier/CuboctahedronRayTransport.lean`.
    """
    from mt_ca.c13_carrier import c13_radial_step

    iv_node = torch.zeros((1, 1, 1, 13, 4), dtype=torch.int64)
    iv_node[0, 0, 0, 0] = torch.tensor([338, 128, 0, 0])
    for m in range(1, 7):
        iv_node[0, 0, 0, m] = torch.tensor([0, 128, 123, 0])
    for m in range(7, 13):
        iv_node[0, 0, 0, m] = torch.tensor([0, 128, 0, 0])

    iv_rad = c13_radial_step(iv_node)
    iv_out = c13_collide_forward(iv_node)
    assert int(iv_rad[0, 0, 0, 0, 0].item()) == 326
    assert int(iv_rad[0, 0, 0, 1, 0].item()) == 1
    assert int(iv_out[0, 0, 0, 0, 0].item()) == 326
    assert int(c13_node_rho_q(iv_out).item()) == 338
    assert torch.equal(c13_collide_reverse(iv_out), iv_node)
