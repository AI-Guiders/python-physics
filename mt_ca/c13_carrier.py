"""Synchronous 13-channel cuboctahedral ray carrier C_13 = {rest} ∪ O_2(3) — pure M-layer integer dynamics.

Implements the exact reversible operator g = g_nl ∘ g_lin formalized in
`lean/MtCarrier/CuboctahedronRayTransport.lean` using strictly M-native discrete
Euler exponential projections E_3(φ) = (C_3(φ), S_3(φ)) (zero continuum sin/cos/exp/pi,
zero floats, zero square roots, zero ad-hoc clamps):

- Capacity decomposition (A5 ∩ A7):
    q_rest ∈ [2, 1024],   q_k ∈ [0, 256] (k = 0..11)
    ⟹ 2 ≤ ρ_q(x) = q_rest(x) + Σ_{k=0}^{11} q_k(x) ≤ 1024 + 12 * 256 = 4096 = K_P².
- Linear 1-tick causal step g_lin (`c13_stream_forward` / `c13_stream_reverse`):
    Synchronous shift of all 12 rays along _FCC_OFFSETS (A1, A2, A3, A12, A13).
- Nonlinear on-site collision g_nl (`c13_collide_forward` / `c13_collide_reverse`):
    1. `c13_radial_step` : O_h-isotropic rest ↔ 12-ray breathing involution gated by |Φ_geom| ≥ 41.
    2. `c13_flux_step`   : Parallel unfolded-billiard flux exchange across the 6 opposite ray pairs
                           (k, k ^ 3) with integer floor division J = (s * |S_3(Δφ)|) // 128.
    3. `c13_pauli_step`  : Root-free SU(2)-invariant Pauli bounce (k ↔ k ^ 3, φ ↦ φ + 256) inside
                           2048 < ρ_q ≤ 4096 via Bloch L1 predicate ρ_q * Q_□² + ‖S‖_1 > K_P² * Q_□².
    4. `c13_phase_step`  : First-order SU(2)-invariant on-site U(1) rotation φ_m ↦ (φ_m + Φ_geom) mod 512
                           (no φ_past history, no secular t² Verlet phase runaway, exact χ_m preservation).
"""

from __future__ import annotations

import torch

from mt_ca.carrier_core import (
    CANONICAL_CARRIER,
    CARRIER,
    apply_heisenberg_floor_core,
    edge_proj_cos_int,
    edge_proj_sin_int,
    ring_face_lut_core,
    wrap_ring_signed,
)
from mt_ca.laplacian import _FCC_OFFSETS

#Passport constants derived purely from d = 3 (CarrierSpec.from_d(3))
REST_FLOOR_Q: int = (CARRIER.d - 1) * 1               # 2
REST_MAX_Q: int = (CARRIER.d - 1) * CARRIER.n_ring    # 1024
RAY_MAX_Q: int = CARRIER.pauli_ticks                  # 256
CELL_MAX_Q: int = CARRIER.k_p * CARRIER.k_p           # 4096
SINGLE_SPIN_MAX_Q: int = CELL_MAX_Q // (CARRIER.d - 1)  # 2048

# 6 disjoint opposite ray pairs in _FCC_OFFSETS (opp(k) = k ^ 3); slot index = 1 + k
OPPOSITE_RAY_SLOT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4),   # (1, 1, 0)  <-> (-1, -1, 0)
    (2, 3),   # (1, -1, 0) <-> (-1, 1, 0)
    (5, 8),   # (1, 0, 1)  <-> (-1, 0, -1)
    (6, 7),   # (1, 0, -1) <-> (-1, 0, 1)
    (9, 12),  # (0, 1, 1)  <-> (0, -1, -1)
    (10, 11), # (0, 1, -1) <-> (0, -1, 1)
)


def c13_node_rho_q(state: torch.Tensor) -> torch.Tensor:
    """Total integer norm ρ_q(x) = q_rest(x) + Σ_{k=0}^{11} q_k(x) ∈ [2, 4096]."""
    return state[..., :, 0].to(torch.int64).sum(dim=-1)


def c13_slot_spin_vec(state: torch.Tensor) -> torch.Tensor:
    """Root-free M-native Bloch spin vector (S_x, S_y, S_z) per slot via E_3 = (C_3, S_3)."""
    c = CANONICAL_CARRIER
    cu, sv = ring_face_lut_core(c.n_ring, state.device)
    q = state[..., 0].to(torch.int64)
    beta = state[..., 1].to(torch.int64) % c.n_ring
    chi = state[..., 3].to(torch.int64) % c.n_ring

    c_beta = cu[beta]
    s_beta = sv[beta]
    sx = q * s_beta * cu[chi]
    sy = q * s_beta * sv[chi]
    sz = q * c.q_square * c_beta
    return torch.stack([sx, sy, sz], dim=-1)


def c13_node_spin_vec(state: torch.Tensor) -> torch.Tensor:
    """Total Bloch spin vector S(x) = Σ_{m ∈ C_13} S_m(x) of shape (..., 3)."""
    return c13_slot_spin_vec(state).sum(dim=-2)


def c13_pauli_predicate(state: torch.Tensor) -> torch.Tensor:
    """Root-free SU(2) Pauli exclusion predicate inside ρ_q ≤ 4096:
    Fires iff ρ_q(x) * Q_□² + (|S_x| + |S_y| + |S_z|) > K_P² * Q_□².
    """
    c = CANONICAL_CARRIER
    q_sq2 = c.q_square * c.q_square
    rho = c13_node_rho_q(state)
    s_vec = c13_node_spin_vec(state)
    s_l1 = s_vec.abs().sum(dim=-1)
    return (rho * q_sq2 + s_l1) > (CELL_MAX_Q * q_sq2)


def c13_node_geom_gate(state: torch.Tensor) -> torch.Tensor:
    """Signed geometric star holonomy gate Φ_geom(x) ∈ (-256, +256] (Heisenberg-deadbanded at 41).

    Depends ONLY on (beta, phi, chi) and total node density ρ_q(x), so it is strictly
    invariant under both `c13_radial_step` and uniform on-site U(1) phase shifts `c13_phase_step`.
    """
    c = CANONICAL_CARRIER
    cu, sv = ring_face_lut_core(c.n_ring, state.device)
    q_sq = c.q_square
    denom_norm = 2 * q_sq * q_sq  # 32768

    rest = state[..., 0:1, :].to(torch.int64)
    rays = state[..., 1:13, :].to(torch.int64)

    c_rest = cu[rest[..., 1] % c.n_ring]
    c_rays = cu[rays[..., 1] % c.n_ring]
    w0 = (q_sq + c_rest) * (q_sq + c_rays)
    w1 = (q_sq - c_rest) * (q_sq - c_rays)

    dphi0 = (rays[..., 2] - rest[..., 2]) % c.n_ring
    dphi1 = ((rays[..., 2] + rays[..., 3]) - (rest[..., 2] + rest[..., 3])) % c.n_ring

    zr_k = (w0 * cu[dphi0] + w1 * cu[dphi1]) // denom_norm
    zi_k = (w0 * sv[dphi0] + w1 * sv[dphi1]) // denom_norm
    wm_k = ((w0 + w1) * q_sq) // denom_norm

    rho = c13_node_rho_q(state)
    zr_sum = rho * zr_k.sum(dim=-1)
    zi_sum = rho * zi_k.sum(dim=-1)
    w_sum = rho * wm_k.sum(dim=-1)

    deficit = w_sum - zr_sum
    sgn = torch.where(zi_sum < 0, -torch.ones_like(zi_sum), torch.ones_like(zi_sum))
    z_drive = zi_sum + sgn * deficit

    eps = c.k_p * q_sq  # 8192
    denom_raw = zr_sum + rho * q_sq + eps
    denom = torch.where(denom_raw <= 0, torch.full_like(denom_raw, eps), denom_raw)
    phi_raw = wrap_ring_signed((c.k_p * z_drive) // denom, c.mod_bits)
    return apply_heisenberg_floor_core(phi_raw, c.dphi_min_ticks)


def c13_radial_step(state: torch.Tensor) -> torch.Tensor:
    """Stage 1 (`C_radial`): Single-quantum Heaviside O_h-isotropic rest ↔ 12-ray dressing involution.

    Matches `Floor1_dressing_f_close` (ρ_Θ = 𝟙[|Φ_geom| ≥ Δφ_disc]): when Φ_geom ≠ 0,
    transposes adjacent pairs (2m ↔ 2m + 1) of u_min inside [α_U, β_U] (leaving an odd top
    endpoint fixed), exchanging at most ±1 quantum per ray (±12 quanta total) per tick with
    exact involution C_radial(C_radial(s)) == s.
    """
    c = CANONICAL_CARRIER
    gate = c13_node_geom_gate(state)
    active = gate != 0
    if not bool(active.any()):
        return state.clone().to(torch.int64)

    out = state.clone().to(torch.int64)
    n_l = c.n_links  # 12
    q_fl = REST_FLOOR_Q  # 2
    q_rest_cap = REST_MAX_Q - q_fl  # 1022
    q_ray_cap = RAY_MAX_Q  # 256

    q_rest = out[..., 0, 0]
    q_rays = out[..., 1:13, 0]

    exc_rest = q_rest - q_fl
    u_rest = exc_rest // n_l
    r_rest = exc_rest % n_l
    u_rest_max = (q_rest_cap - r_rest) // n_l

    u_min = q_rays.amin(dim=-1)
    u_max = q_rays.amax(dim=-1)
    delta_max = u_max - u_min
    u_min_max = q_ray_cap - delta_max

    u_tot = u_rest + u_min
    alpha_u = torch.clamp(u_tot - u_rest_max, min=0)
    beta_u = torch.minimum(u_min_max, u_tot)
    span_len = beta_u - alpha_u + 1

    idx = u_min - alpha_u
    is_even = (idx % 2) == 0
    idx_even = torch.where(idx + 1 < span_len, idx + 1, idx)
    idx_odd = idx - 1
    idx_new = torch.where(is_even, idx_even, idx_odd)

    u_min_new = torch.where(span_len > 0, alpha_u + idx_new, u_min)
    u_rest_new = u_tot - u_min_new
    du = u_min_new - u_min

    out[..., 0, 0] = torch.where(active, q_fl + n_l * u_rest_new + r_rest, q_rest)
    out[..., 1:13, 0] = torch.where(active.unsqueeze(-1), q_rays + du.unsqueeze(-1), q_rays)
    return out


def c13_billiard_pair_step(
    s1: torch.Tensor,
    s2: torch.Tensor,
    *,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unfolded-billiard opposite-ray flux step matching `billiardStepPairOp` in Lean 4."""
    c = CANONICAL_CARRIER
    _, sv = ring_face_lut_core(c.n_ring, s1.device)

    s1 = s1.to(torch.int64)
    s2 = s2.to(torch.int64)
    q1, b1, p1, c1 = s1[..., 0], s1[..., 1], s1[..., 2], s1[..., 3]
    q2, b2, p2, c2 = s2[..., 0], s2[..., 1], s2[..., 2], s2[..., 3]

    s = q1 + q2
    alpha = torch.clamp(s - RAY_MAX_Q, min=0)
    beta = torch.clamp(s, max=RAY_MAX_Q)
    n_span = beta - alpha

    dphi = wrap_ring_signed(p2 - p1, c.mod_bits)
    adphi = dphi.abs()
    s_abs = sv[(p2 - p1) % c.n_ring].abs()
    j = (s * s_abs) // c.q_square

    active = (adphi >= c.dphi_min_ticks) & (dphi != c.pauli_ticks) & (n_span > 0) & (j > 0)
    if not bool(active.any()):
        return s1.clone(), s2.clone()

    is_pos = dphi > 0
    x = q1 - alpha
    u = torch.where(is_pos, x, 2 * n_span + 1 - x)
    mod_len = torch.where(n_span > 0, 2 * (n_span + 1), torch.full_like(n_span, 2))
    u_new = (u - j) % mod_len if reverse else (u + j) % mod_len

    is_pos_new = u_new <= n_span
    x_new = torch.where(is_pos_new, u_new, 2 * n_span + 1 - u_new)
    q1_cand = alpha + x_new
    q2_cand = s - q1_cand

    q1_out = torch.where(active, q1_cand, q1)
    q2_out = torch.where(active, q2_cand, q2)

    swap_fiber = active & (is_pos_new != is_pos)
    b1_out = torch.where(swap_fiber, b2, b1)
    p1_out = torch.where(swap_fiber, p2, p1)
    c1_out = torch.where(swap_fiber, c2, c1)

    b2_out = torch.where(swap_fiber, b1, b2)
    p2_out = torch.where(swap_fiber, p1, p2)
    c2_out = torch.where(swap_fiber, c1, c2)

    return (
        torch.stack([q1_out, b1_out, p1_out, c1_out], dim=-1),
        torch.stack([q2_out, b2_out, p2_out, c2_out], dim=-1),
    )


def c13_flux_step(state: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
    """Stage 2 (`C_flux`): Parallel unfolded-billiard flux exchange across all 6 opposite ray pairs."""
    out = state.clone().to(torch.int64)
    for idx_a, idx_b in OPPOSITE_RAY_SLOT_PAIRS:
        ra, rb = c13_billiard_pair_step(out[..., idx_a, :], out[..., idx_b, :], reverse=reverse)
        out[..., idx_a, :] = ra
        out[..., idx_b, :] = rb
    return out


def c13_pauli_step(state: torch.Tensor) -> torch.Tensor:
    """Stage 3 (`C_pauli`): Root-free SU(2) Pauli ray reflection + 256-tick half-turn involution."""
    c = CANONICAL_CARRIER
    fire = c13_pauli_predicate(state)
    if not bool(fire.any()):
        return state.clone().to(torch.int64)

    out = state.clone().to(torch.int64)
    bounced = out.clone()
    for idx_a, idx_b in OPPOSITE_RAY_SLOT_PAIRS:
        bounced[..., idx_a, :] = out[..., idx_b, :]
        bounced[..., idx_b, :] = out[..., idx_a, :]
    bounced[..., :, 2] = (bounced[..., :, 2] + c.pauli_ticks) % c.n_ring

    mask = fire.unsqueeze(-1).unsqueeze(-1)
    return torch.where(mask, bounced, out)


def c13_phase_step(state: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
    """Stage 4 (`C_phase`): First-order SU(2)-invariant on-site U(1) phase rotation."""
    c = CANONICAL_CARRIER
    gate = c13_node_geom_gate(state)
    delta = -gate if reverse else gate
    out = state.clone().to(torch.int64)
    out[..., :, 2] = (out[..., :, 2] + delta.unsqueeze(-1)) % c.n_ring
    return out


def c13_collide_forward(state: torch.Tensor) -> torch.Tensor:
    """Full on-site nonlinear collision g_nl = C_phase ∘ C_pauli ∘ C_flux ∘ C_radial."""
    s = c13_radial_step(state)
    s = c13_flux_step(s, reverse=False)
    s = c13_pauli_step(s)
    s = c13_phase_step(s, reverse=False)
    return s


def c13_collide_reverse(state: torch.Tensor) -> torch.Tensor:
    """Literal on-site inverse collision g_nl⁻¹ = C_radial ∘ C_flux⁻¹ ∘ C_pauli ∘ C_phase⁻¹."""
    s = c13_phase_step(state, reverse=True)
    s = c13_pauli_step(s)
    s = c13_flux_step(s, reverse=True)
    s = c13_radial_step(s)
    return s


def c13_stream_forward(state: torch.Tensor) -> torch.Tensor:
    """Linear 1-tick causal streaming g_lin along the 12 cuboctahedron directions _FCC_OFFSETS."""
    out = state.clone().to(torch.int64)
    for k, (dz, dy, dx) in enumerate(_FCC_OFFSETS):
        out[..., 1 + k, :] = torch.roll(state[..., 1 + k, :], shifts=(dz, dy, dx), dims=(0, 1, 2))
    return out


def c13_stream_reverse(state: torch.Tensor) -> torch.Tensor:
    """Literal 1-tick inverse streaming g_lin⁻¹ along -_FCC_OFFSETS."""
    out = state.clone().to(torch.int64)
    for k, (dz, dy, dx) in enumerate(_FCC_OFFSETS):
        out[..., 1 + k, :] = torch.roll(state[..., 1 + k, :], shifts=(-dz, -dy, -dx), dims=(0, 1, 2))
    return out


def c13_step_forward(state: torch.Tensor) -> torch.Tensor:
    """Full 1-tick M-layer forward evolution g = g_nl ∘ g_lin on C_13."""
    return c13_collide_forward(c13_stream_forward(state))


def c13_step_reverse(state: torch.Tensor) -> torch.Tensor:
    """Full 1-tick M-layer reverse evolution g⁻¹ = g_lin⁻¹ ∘ g_nl⁻¹ on C_13 (zero history stack)."""
    return c13_stream_reverse(c13_collide_reverse(state))


# ---------------------------------------------------------------------------
# Pure M-native (zero float / zero sqrt / zero pi) Readouts & World Seeds
# ---------------------------------------------------------------------------


def atan2_l1_ring_int(y_val: torch.Tensor, x_val: torch.Tensor) -> torch.Tensor:
    """Exact M-native root-free inverse tangent atan2L1RingQ(Q_□, Y, X) ∈ [0, 512)
    matching `lean/Constructive/InverseTrigHyperbolic.lean:atan2L1RingQ`.
    """
    q_sq = CANONICAL_CARRIER.q_square  # 128
    y = y_val.to(torch.int64)
    x = x_val.to(torch.int64)
    c_abs = x.abs()
    s_abs = y.abs()
    l1 = torch.where((c_abs + s_abs) > 0, c_abs + s_abs, torch.ones_like(c_abs))
    base = (q_sq * s_abs) // l1

    q1 = base
    q2 = 2 * q_sq - base
    q3 = 2 * q_sq + base
    q4 = (4 * q_sq - base) % (4 * q_sq)

    upper = torch.where(x >= 0, q1, q2)
    lower = torch.where(x < 0, q3, q4)
    return torch.where(y >= 0, upper, lower) % (4 * q_sq)


def c13_node_euler_spinor_int(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Root-free M-native integer spinor readout (Z0_re, Z0_im, Z1_re, Z1_im) via E_3 = (C_3, S_3)."""
    c = CANONICAL_CARRIER
    cu, sv = ring_face_lut_core(c.n_ring, state.device)
    q_sq = c.q_square

    q = state[..., 0].to(torch.int64)
    beta = state[..., 1].to(torch.int64) % c.n_ring
    phi0 = state[..., 2].to(torch.int64) % c.n_ring
    phi1 = (phi0 + state[..., 3].to(torch.int64)) % c.n_ring

    c_beta = cu[beta]
    w0 = q * (q_sq + c_beta)
    w1 = q * (q_sq - c_beta)

    z0_re = (w0 * cu[phi0]).sum(dim=-1)
    z0_im = (w0 * sv[phi0]).sum(dim=-1)
    z1_re = (w1 * cu[phi1]).sum(dim=-1)
    z1_im = (w1 * sv[phi1]).sum(dim=-1)
    return z0_re, z0_im, z1_re, z1_im


def c13_node_phases_int(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Root-free M-native integer phases (phi0, phi1, chi_bloch) ∈ [0, 512)³ at each lattice site.

    `chi_bloch = atan2_l1_ring_int(S_y, S_x)` reads the U(1)-gauge-invariant off-diagonal
    Hermitian spin coherence Γ₁₀ = Σ_{m ∈ C₁₃} z_{m,1} z_{m,0}* directly from `c13_node_spin_vec`.
    """
    z0_re, z0_im, z1_re, z1_im = c13_node_euler_spinor_int(state)
    phi0 = atan2_l1_ring_int(z0_im, z0_re)
    phi1 = atan2_l1_ring_int(z1_im, z1_re)
    s_vec = c13_node_spin_vec(state)
    chi_bloch = atan2_l1_ring_int(s_vec[..., 1], s_vec[..., 0])
    return phi0, phi1, chi_bloch


def ring_contour_winding_2d_int(phase_2d: torch.Tensor, cy: int, cx: int, radius: int) -> int:
    """Exact integer topological winding number n ∈ ℤ around a square contour of radius `r` on Z_512
    (zero pi, zero floats — uses exact branch-carry edge jumps `(dphi + 255) // 512`).
    """
    n_ring = CANONICAL_CARRIER.n_ring  # 512
    p = phase_2d.to(torch.int64) % n_ring
    y0, y1 = cy - radius, cy + radius
    x0, x1 = cx - radius, cx + radius

    accum_ticks = 0
    for x in range(x0, x1):
        accum_ticks += int(wrap_ring_signed(p[y0, x + 1] - p[y0, x]).item())
    for y in range(y0, y1):
        accum_ticks += int(wrap_ring_signed(p[y + 1, x1] - p[y, x1]).item())
    for x in range(x1, x0, -1):
        accum_ticks += int(wrap_ring_signed(p[y1, x - 1] - p[y1, x]).item())
    for y in range(y1, y0, -1):
        accum_ticks += int(wrap_ring_signed(p[y - 1, x0] - p[y, x0]).item())
    # Exact rounding to nearest integer multiple of 512
    return (accum_ticks + 256) // 512 if accum_ticks >= 0 else -((-accum_ticks + 256) // 512)


def c13_vacuum_boil_3d(
    nz: int,
    ny: int,
    nx: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Isotropic seam-free `iso_mod2_20` vacuum on C_13 (ρ_q ≡ 2, q_k ≡ 0, beta ≡ 128)."""
    c = CARRIER
    dev = torch.device(device)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=dev, dtype=torch.int64),
        torch.arange(ny, device=dev, dtype=torch.int64),
        torch.arange(nx, device=dev, dtype=torch.int64),
        indexing="ij",
    )
    half_step = c.dphi_min_ticks // 2  # 20
    phi_bg = (half_step * ((xx & 1) + (yy & 1) + (zz & 1))) % c.n_ring

    state = torch.zeros((nz, ny, nx, 13, 4), device=dev, dtype=torch.int64)
    state[..., 0, 0] = REST_FLOOR_Q
    state[..., :, 1] = c.q_square  # beta = 128 (equal spinor weights)
    state[..., :, 2] = phi_bg.unsqueeze(-1)
    return state


def c13_universe_iv263_3d(
    nz: int,
    ny: int,
    nx: int,
    *,
    device: torch.device | str = "cpu",
    iv_9bit: int = CARRIER.iv_9bit,
    radius: int = CARRIER.iv_radius,
) -> torch.Tensor:
    """Parameter-free initial state Ψ⁰ = IV(3) = 263 on C_13 over isotropic `iso_mod2_20` vacuum."""
    c = CARRIER
    dev = torch.device(device)
    state = c13_vacuum_boil_3d(nz, ny, nx, device=dev)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=dev, dtype=torch.int64),
        torch.arange(ny, device=dev, dtype=torch.int64),
        torch.arange(nx, device=dev, dtype=torch.int64),
        indexing="ij",
    )
    cz, cy, cx = nz // 2, ny // 2, nx // 2
    octant_idx = ((zz >= cz).long() << 2) | ((yy >= cy).long() << 1) | (xx >= cx).long()
    b_chir = (int(iv_9bit) >> (c.mod_bits - 1)) & 1
    mask8 = int(iv_9bit) & ((1 << (c.mod_bits - 1)) - 1)
    sgn = 2 * b_chir - 1

    r2 = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
    in_ball = r2 <= int(radius) ** 2
    bit_m1 = (mask8 >> octant_idx) & 1
    bit_m2 = (mask8 >> (octant_idx ^ c.d)) & 1

    dphi0 = torch.where(in_ball, sgn * bit_m1 * c.iv_phase_shift_ticks, torch.zeros_like(zz))
    dphi1 = torch.where(in_ball, sgn * bit_m2 * c.iv_phase_shift_ticks, torch.zeros_like(zz))
    chi = (dphi1 - dphi0) % c.n_ring

    iv_rho_q = 2 * (c.iv_amplitude_mu ** 2)  # 2 * 13² = 338 = 2 + 12 * 28
    state[..., 0, 0] = torch.where(in_ball, torch.full_like(zz, iv_rho_q), state[..., 0, 0])
    state[..., :, 2] = (state[..., :, 2] + dphi0.unsqueeze(-1)) % c.n_ring
    state[..., :, 3] = chi.unsqueeze(-1)
    return state
