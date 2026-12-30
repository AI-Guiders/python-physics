"""Exact B_1 = K^2 visibility and blind-spot metrics on O_2(3) (3+1 periodic lattice).

Mirrors:
  - lean/Constructive/ProjectiveMeasurementInverse.lean
  - lean/MtCarrier/MeasurementInverseBN.lean
  - c-physics/src/lab/panel.c (dqm_bn_visibility_g0)

All core energy totals are exact integers (zero floats):
  - e_total        = sum F^2
  - e_k1_scaled    = sum (12 * K F)^2          (||K F||^2 = e_k1_scaled / 144)
  - e_b1_scaled    = sum (144 * B_1 F)^2       (||B_1 F||^2 = e_b1_scaled / 20736)
  - e_loss1_scaled = sum (144 * F - 144 * B_1 F)^2  (||(I - B_1) F||^2 = e_loss1_scaled / 20736)
"""
from __future__ import annotations

import math

import torch

O2_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
    (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
    (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
)


def o2_sum_3d(field: torch.Tensor) -> torch.Tensor:
    """Exact 12-neighbor O_2(3) sum (= 12 * K[field]) on a periodic (nz, ny, nx) tensor."""
    x = field.to(torch.int64)
    acc = torch.zeros_like(x)
    for dz, dy, dx in O2_OFFSETS:
        acc = acc + torch.roll(x, shifts=(-dz, -dy, -dx), dims=(0, 1, 2))
    return acc


def bn_visibility_metrics(field: torch.Tensor) -> dict[str, int | float]:
    """Exact integer energy decomposition for K and B_1 = K^2 plus float ratios."""
    f = field.to(torch.int64)
    k1 = o2_sum_3d(f)
    b1 = o2_sum_3d(k1)
    loss1 = 144 * f - b1

    e_total = int((f * f).sum().item())
    e_k1_scaled = int((k1 * k1).sum().item())
    e_b1_scaled = int((b1 * b1).sum().item())
    e_loss1_scaled = int((loss1 * loss1).sum().item())

    if e_total == 0:
        k1_vis = 0.0
        b1_vis = 0.0
        b1_blind = 0.0
    else:
        k1_vis = e_k1_scaled / (144.0 * e_total)
        b1_vis = e_b1_scaled / (20736.0 * e_total)
        b1_blind = e_loss1_scaled / (20736.0 * e_total)

    return {
        "e_total": e_total,
        "e_k1_scaled": e_k1_scaled,
        "e_b1_scaled": e_b1_scaled,
        "e_loss1_scaled": e_loss1_scaled,
        "k1_vis_frac": k1_vis,
        "b1_vis_frac": b1_vis,
        "b1_blind_frac": b1_blind,
    }


def bn_ker_frac_fft(field: torch.Tensor, tol: float = 1e-12) -> float:
    """Fraction of Parseval energy sitting strictly inside ker(K) = ker(B_N)."""
    f = field.to(torch.float64)
    nz, ny, nx = f.shape
    f_hat = torch.fft.fftn(f)
    power = (f_hat.real * f_hat.real + f_hat.imag * f_hat.imag)
    total = float(power.sum().item())
    if total == 0.0:
        return 0.0

    kz = 2.0 * math.pi * torch.arange(nz, device=f.device, dtype=torch.float64) / nz
    ky = 2.0 * math.pi * torch.arange(ny, device=f.device, dtype=torch.float64) / ny
    kx = 2.0 * math.pi * torch.arange(nx, device=f.device, dtype=torch.float64) / nx
    cz, cy, cx = torch.cos(kz)[:, None, None], torch.cos(ky)[None, :, None], torch.cos(kx)[None, None, :]
    k_hat = (cx * cy + cy * cz + cz * cx) / 3.0
    ker_mask = k_hat.abs() < tol
    return float(power[ker_mask].sum().item()) / total
