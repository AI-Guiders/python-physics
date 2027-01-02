"""verify_checks.cosmology — ISM screen / CMB-forward dogfood (META §3.0.1 exploratory)."""

from __future__ import annotations

from mt_ca.ism_screen import evaluate_ism_screen_v1, evaluate_ism_screen_v2
from mt_ca.si_constants import SI


def check_ism_screen_v0(device: str = "cpu") -> dict:
    """Fast verify: v1 gates (v2 physics, no sim decay / N_CMB)."""
    del device
    bath = SI.vacuum_bath_row()
    log10_gap = float(bath["log10_T_M_bath_over_CMB"])
    row = evaluate_ism_screen_v1(log10_T_M_over_CMB=log10_gap)
    row["T_M_bath_K"] = bath["T_M_bath_K"]
    return row


def check_ism_screen_v0_sim(size: int = 32, device: str = "cpu") -> dict:
    """Heavier row: wall rms + ν decay extrapolation to N_CMB (v2)."""
    import sys
    from pathlib import Path

    import torch

    from mt_ca.config import MConfig
    from mt_ca.simulator import LatticeFluidSimulator
    from mt_ca.t_validation import nu_coarse_passes

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_cmb_forward_envelope import calibrate_wall_row  # noqa: WPS433

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    block = 4
    nz = size
    cfg = MConfig.for_stencil("fcc")
    sim = LatticeFluidSimulator(nz, nz, cfg, nz=nz, device=device)
    nu_list = [1, 4, 16, 64, 256]
    cal = calibrate_wall_row(
        sim,
        cfg,
        nz=nz,
        relaxation=128,
        delta_angle=0.125,
        axis="x",
        block=block,
        iz=nz // 2,
        nu_passes=nu_list,
    )
    bath = SI.vacuum_bath_row()
    bubble = SI.bubble_tick_row()
    nu_ncmb = float(nu_coarse_passes(int(bubble["N_CMB"]), block))
    row = evaluate_ism_screen_v2(
        log10_T_M_over_CMB=float(bath["log10_T_M_bath_over_CMB"]),
        rms_rel_wall=float(cal["rms_rel"]),
        smooth_decay=cal["smooth_decay"],
        nu_at_N_CMB=nu_ncmb,
        block=block,
    )
    row["dims"] = f"{nz}^3"
    row["relaxation"] = cal["relaxation"]
    row["delta_angle"] = cal["delta_angle"]
    row["measured_max_rel"] = cal["max_rel"]
    row["N_CMB_sci"] = bubble["N_CMB_sci"]
    return row


def check_cmb_natural_thermodynamics(device: str = "cpu") -> dict:
    """Verify closed natural-scale (k_B-free) recombination and CMB thermal quanta from η_B = (45/208)α_fs^4."""
    del device
    row = dict(SI.cmb_natural_thermodynamics_row())
    row["id"] = "Cosmo_CMB_natural_thermodynamics"
    return row


def check_iv263_two_epoch_bottleneck(device: str = "cpu") -> dict:
    """CE-C-04 — Parameter-free Ψ⁰ = IV(3) = 263 evolution on the reversible C₁₃ ray carrier.

    Verifies genuine M-native density transport, self-focusing above initial ρ_q = 338,
    exact A3 conservation, A5/A7 bounds [2, 4096], monopole-free vortex nucleation,
    3-plane winding hierarchy N(1) > N(2) > N(3) > 0, checkpoint resume, and bit-exact A13 time-reversal.
    """
    import torch

    from mt_ca.c13_carrier import (
        CARRIER,
        CELL_MAX_Q,
        REST_FLOOR_Q,
        c13_node_geom_gate,
        c13_node_phases_int,
        c13_node_rho_q,
        c13_step_forward,
        c13_step_reverse,
        c13_universe_iv263_3d,
        ring_contour_winding_2d_int,
        wrap_ring_signed,
    )

    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    c_spec = CARRIER
    n_ring = c_spec.n_ring  # 512
    phi_min = c_spec.dphi_min_ticks  # 41
    d_spatial = c_spec.d  # 3

    size = 24
    st0 = c13_universe_iv263_3d(size, size, size, device=dev)
    rho0 = c13_node_rho_q(st0)
    mass0 = int(rho0.sum().item())
    excited0 = int((rho0 > REST_FLOOR_Q).sum().item())
    iv_rho0 = int(rho0.max().item())  # 338

    def _plaquettes_3d(state: torch.Tensor) -> tuple[bool, int, int]:
        phi, _, _ = c13_node_phases_int(state)
        phi_x = torch.roll(phi, shifts=-1, dims=2)
        phi_y = torch.roll(phi, shifts=-1, dims=1)
        phi_xy = torch.roll(phi, shifts=(-1, -1), dims=(1, 2))
        d12, d23, d34, d41 = phi_x - phi, phi_xy - phi_x, phi_y - phi_xy, phi - phi_y
        a12, a23 = wrap_ring_signed(d12), wrap_ring_signed(d23)
        a34, a41 = wrap_ring_signed(d34), wrap_ring_signed(d41)
        k12, k23 = (d12 - a12) // n_ring, (d23 - a23) // n_ring
        k34, k41 = (d34 - a34) // n_ring, (d41 - a41) // n_ring
        n_a = (a12 + a23 + a34 + a41) // n_ring
        n_k = -(k12 + k23 + k34 + k41)
        qr_ok = bool(torch.equal(n_a, n_k))

        ex = torch.div(torch.roll(phi, -1, dims=2) - phi + 255, n_ring, rounding_mode="floor")
        ey = torch.div(torch.roll(phi, -1, dims=1) - phi + 255, n_ring, rounding_mode="floor")
        ez = torch.div(torch.roll(phi, -1, dims=0) - phi + 255, n_ring, rounding_mode="floor")
        n_xy = -(ex + torch.roll(ey, -1, dims=2) - torch.roll(ex, -1, dims=1) - ey)
        n_xz = -(ex + torch.roll(ez, -1, dims=2) - torch.roll(ex, -1, dims=0) - ez)
        n_yz = -(ey + torch.roll(ez, -1, dims=1) - torch.roll(ey, -1, dims=0) - ez)
        div_cube = (
            (torch.roll(n_xy, -1, dims=0) - n_xy)
            - (torch.roll(n_xz, -1, dims=1) - n_xz)
            + (torch.roll(n_yz, -1, dims=2) - n_yz)
        )
        total_plaq = int((n_xy.abs() + n_xz.abs() + n_yz.abs()).sum().item())
        max_div = int(div_cube.abs().max().item())
        return qr_ok, total_plaq, max_div

    id_t0, v_plaq_t0, div_t0 = _plaquettes_3d(st0)
    st = c13_step_forward(st0)
    id_t1, v_plaq_t1, div_t1 = _plaquettes_3d(st)
    st = c13_step_forward(st)
    id_t2, v_plaq_t2, div_t2 = _plaquettes_3d(st)

    counts_by_w = {1: 0, 2: 0, 3: 0}
    max_rho_peak = iv_rho0
    bounds_and_mass_ok = True
    excited_8 = 0
    photons_8 = 0
    excited_64 = 0
    photons_64 = 0
    ckpt_64: torch.Tensor | None = None

    for t in range(3, 97):
        st = c13_step_forward(st)
        rho = c13_node_rho_q(st)
        cur_min = int(rho.min().item())
        cur_max = int(rho.max().item())
        if int(rho.sum().item()) != mass0 or cur_min < REST_FLOOR_Q or cur_max > CELL_MAX_Q:
            bounds_and_mass_ok = False
        if cur_max > max_rho_peak:
            max_rho_peak = cur_max

        if t == 8:
            excited_8 = int((rho > REST_FLOOR_Q).sum().item())
            photons_8 = int((c13_node_geom_gate(st).abs() // phi_min).sum().item())
        elif t == 64:
            ckpt_64 = st.clone()
            excited_64 = int((rho > REST_FLOOR_Q).sum().item())
            photons_64 = int((c13_node_geom_gate(st).abs() // phi_min).sum().item())

        if t % 8 == 0:
            p0, _, _ = c13_node_phases_int(st)
            inner = rho[4:-4, 4:-4, 4:-4].reshape(-1)
            topk = torch.topk(inner, k=16).indices
            span = size - 8
            for idx in topk.tolist():
                iz = idx // (span * span) + 4
                iy = (idx // span) % span + 4
                ix = idx % span + 4
                for ph_slice, a, b in (
                    (p0[iz], iy, ix),
                    (p0[:, iy, :], iz, ix),
                    (p0[:, :, ix], iz, iy),
                ):
                    w = abs(ring_contour_winding_2d_int(ph_slice, a, b, radius=3))
                    if w in counts_by_w:
                        counts_by_w[w] += 1

    assert ckpt_64 is not None
    resumed = ckpt_64.clone()
    for _ in range(32):
        resumed = c13_step_forward(resumed)
    ckpt_resume_ok = bool(torch.equal(resumed, st))

    rev = st.clone()
    for _ in range(32):
        rev = c13_step_reverse(rev)
    reverse_exact_ok = bool(torch.equal(rev, ckpt_64))

    total_w_mass = counts_by_w[1] + 2 * counts_by_w[2] + 3 * counts_by_w[3]
    w2_mass_share = (2.0 * counts_by_w[2]) / float(total_w_mass) if total_w_mass > 0 else 0.0

    ok = (
        id_t0
        and id_t1
        and id_t2
        and (div_t0 == 0 and div_t1 == 0 and div_t2 == 0)
        and v_plaq_t0 == 0
        and v_plaq_t2 > v_plaq_t1 > 0
        and bounds_and_mass_ok
        and max_rho_peak > iv_rho0
        and excited_64 > excited_8 > excited0
        and photons_64 > photons_8 > 1000
        and counts_by_w[1] > counts_by_w[2] > counts_by_w[3] > 0
        and d_spatial == 3
        and ckpt_resume_ok
        and reverse_exact_ok
    )
    return {
        "id": "Cosmo_IV263_two_epoch_bottleneck",
        "world_seed": "c13_universe_iv263_3d",
        "quotient_remainder_identity_ok": id_t0 and id_t1 and id_t2,
        "gauss_monopole_div_t0_t1_t2": (div_t0, div_t1, div_t2),
        "vortex_plaquettes_t0_t1_t2": (v_plaq_t0, v_plaq_t1, v_plaq_t2),
        "total_mass_q_conserved": mass0,
        "bounds_a5_a7_exact": bounds_and_mass_ok,
        "iv_initial_rho_q": iv_rho0,
        "peak_self_focused_rho_q": max_rho_peak,
        "excited_sites_t0_t8_t64": (excited0, excited_8, excited_64),
        "photon_quanta_t8_t64": (photons_8, photons_64),
        "winding_node_counts_1_2_3": counts_by_w,
        "w2_winding_mass_share": w2_mass_share,
        "checkpoint_64_resume_bit_exact": ckpt_resume_ok,
        "a13_reverse_32ticks_bit_exact": reverse_exact_ok,
        "ok": ok,
        "note": (
            "CE-C-04 on reversible M-native C_13 ray carrier: exact A3 mass conservation, "
            "2 <= rho_q <= 4096 without clamps, self-focusing rho_q > 338, monopole-free vortex birth, "
            "N(1)>N(2)>N(3)>0 winding hierarchy, and bit-exact checkpoint/time-reversal"
        ),
    }

