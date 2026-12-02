"""Closed-form bias-free gated-MLP arithmetic primitives for cold-expert compilation.

Implements the exact analytical constructions from:
"Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights"
  - Theorem 1: Two-neuron saturating step gate
  - Theorem 2: Exact two-neuron SwiGLU / GeGLU squaring
  - Theorem 3: Four-neuron scale-balanced bilinear product
  - Proposition 1: Gated-MLP neuron gauge equivariance
  - Proposition 3: Spectral-product lower bound for gated-MLP step circuits
  - Unembedding pre-image readout through fixed output vocabulary matrices
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F

ActivationName = Literal["silu", "gelu", "gelu_tanh"]


def gated_activation(x: torch.Tensor, activation: ActivationName = "silu") -> torch.Tensor:
    """Evaluate a gated activation sigma_Phi(u) = u * Phi(u) with Phi(u) + Phi(-u) = 1."""
    if activation == "silu":
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x, approximate="none")
    if activation == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    raise ValueError(f"Unsupported activation: {activation!r}. Expected 'silu', 'gelu', or 'gelu_tanh'.")


def step_gate_off_bound(delta_margin: float, slope: float, width: float, ref_b: float = 1.0) -> float:
    """Analytical Theorem 1 off-state suppression upper bound for k * delta_margin >= 2."""
    kd = slope * delta_margin
    if kd < 2.0:
        raise ValueError(f"Theorem 1 off-state bound requires slope * delta_margin >= 2 (got {kd:.3f}).")
    return (ref_b / (slope * width)) * kd * math.exp(-kd)


def step_gate_on_bound(delta_plus: float, slope: float, width: float, ref_b: float = 1.0) -> float:
    """Analytical Theorem 1 asymptotic plateau error upper bound |Phi_step(s, b) - b^2|."""
    kp = slope * delta_plus
    if kp < 2.0:
        raise ValueError(f"Theorem 1 plateau bound requires slope * delta_plus >= 2 (got {kp:.3f}).")
    kdw = slope * width * ref_b
    return (ref_b / (slope * width)) * ((kp + kdw) * math.exp(-(kp + kdw)) + kp * math.exp(-kp))


def inverse_rmsnorm_read_vector(
    direction: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    good_indices: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Form inverse-gain read vector v_tilde = diag_Igood(w_post)^{-1} v.

    Satisfies <v_tilde, RMSNorm(h; w_post)> = <v, h> / r(h) without editing RMSNorm weights.
    """
    v = direction.float()
    w = rmsnorm_weight.float()
    out = torch.zeros_like(v)
    if good_indices is None:
        mask = w.abs() > eps
        out[mask] = v[mask] / w[mask]
    else:
        idx = good_indices.long()
        out[idx] = v[idx] / w[idx].clamp_min(eps)
    return out


def construct_orthogonal_beacon_basis(
    d_model: int,
    n_tenants: int,
    bus_dim: int,
    good_indices: torch.Tensor | None = None,
    cov_matrix: torch.Tensor | None = None,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Construct an orthonormal program-private residual bus and mutually orthogonal tenant beacons.

    If `cov_matrix` (calibration residual second-moment matrix on `good_indices`) is provided,
    extracts the lowest-energy eigenvectors (quiet spectral tail of host prose). Otherwise,
    draws a reproducible QR-orthonormal basis supported on `good_indices`.

    Returns:
        dict with keys:
          - `bus`: (bus_dim, d_model) orthonormal rows spanning U_sub
          - `beacons`: (n_tenants, d_model) unit vectors mutually orthogonal and orthogonal to U_sub
          - `good_indices`: 1D index tensor of active coordinates
    """
    if good_indices is None:
        good_indices = torch.arange(d_model, dtype=torch.long)
    else:
        good_indices = good_indices.long()

    n_good = int(good_indices.numel())
    needed = n_tenants + bus_dim
    if needed > n_good:
        raise ValueError(f"Requested {needed} orthogonal directions, but only {n_good} coordinates available.")

    if cov_matrix is not None:
        cov = cov_matrix.float()
        if cov.shape != (n_good, n_good):
            raise ValueError(f"Expected cov_matrix shape ({n_good}, {n_good}), got {tuple(cov.shape)}.")
        sym = 0.5 * (cov + cov.T)
        _eigvals, eigvecs = torch.linalg.eigh(sym)
        # Ascending eigenvalues -> lowest-energy quiet tail first
        basis_sub = eigvecs[:, :needed].T  # (needed, n_good)
    else:
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn((n_good, needed), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw, mode="reduced")
        basis_sub = q.T  # (needed, n_good)

    full_basis = torch.zeros((needed, d_model), dtype=torch.float32)
    full_basis[:, good_indices] = basis_sub
    return {
        "beacons": full_basis[:n_tenants].contiguous(),
        "bus": full_basis[n_tenants : n_tenants + bus_dim].contiguous(),
        "good_indices": good_indices,
    }


def unembedding_preimage(
    W_lm: torch.Tensor,
    token_id: int,
    final_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean-centered unit unembedding pre-image u_out(t*) for decoding through a fixed lm_head."""
    w = W_lm.float()
    row = w[token_id] - w.mean(dim=0)
    if final_norm_weight is not None:
        row = row * final_norm_weight.float()
    return row / row.norm().clamp_min(1e-12)


class ExpertBuilder:
    """Analytical neuron packer for a single bias-free gated-MLP MoE expert.

    Stores $(W_{\\mathrm{gate}}, W_{\\mathrm{up}}, W_{\\mathrm{down}})$ with shapes:
      - `W_gate`: (ff_dim, d_model)
      - `W_up`:   (ff_dim, d_model)
      - `W_down`: (d_model, ff_dim)
    """

    def __init__(self, d_model: int, ff_dim: int, device: str | torch.device = "cpu") -> None:
        self.d_model = int(d_model)
        self.ff_dim = int(ff_dim)
        self.device = torch.device(device)
        self.W_gate = torch.zeros((self.ff_dim, self.d_model), dtype=torch.float32, device=self.device)
        self.W_up = torch.zeros((self.ff_dim, self.d_model), dtype=torch.float32, device=self.device)
        self.W_down = torch.zeros((self.d_model, self.ff_dim), dtype=torch.float32, device=self.device)
        self.ptr = 0

    def add_neuron(self, g_vec: torch.Tensor, u_vec: torch.Tensor, d_vec: torch.Tensor) -> int:
        if self.ptr >= self.ff_dim:
            raise OverflowError(f"Expert intermediate budget exceeded ({self.ff_dim} neurons).")
        idx = self.ptr
        self.W_gate[idx] = g_vec.to(device=self.device, dtype=torch.float32)
        self.W_up[idx] = u_vec.to(device=self.device, dtype=torch.float32)
        self.W_down[:, idx] = d_vec.to(device=self.device, dtype=torch.float32)
        self.ptr += 1
        return idx

    def add_linear(
        self,
        ref_vec: torch.Tensor,
        read_vec: torch.Tensor,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        gate_gain: float = 8.0,
        activation: ActivationName = "silu",
    ) -> int:
        """Signed linear transfer (1 neuron): writes scale * <read_vec, y> * out_vec when <ref_vec, y> = 1."""
        denom = float(gated_activation(torch.tensor(gate_gain, dtype=torch.float32), activation=activation).item())
        return self.add_neuron(gate_gain * ref_vec, read_vec, (scale / denom) * out_vec)

    def add_step_gate(
        self,
        ref_vec: torch.Tensor,
        signal_vec: torch.Tensor,
        out_vec: torch.Tensor,
        threshold: float = 0.35,
        width: float = 0.30,
        scale: float = 1.0,
        slope: float = 30.0,
        up_scale: float = 0.5,
    ) -> tuple[int, int]:
        """Two-neuron saturating step gate (Theorem 1).

        Writes `scale * Phi_step(s, b) * out_vec` where `s = <signal_vec, y>` and `b = <ref_vec, y>`.
        For `b = 1`, approaches `0` for `s << threshold` and `scale` for `s >> threshold + width`.
        """
        if width <= 0.0 or slope <= 0.0:
            raise ValueError("Step gate requires strictly positive width and slope.")
        g_pos = slope * (signal_vec - threshold * ref_vec)
        g_neg = slope * (signal_vec - (threshold + width) * ref_vec)
        u_shared = up_scale * ref_vec
        amp = scale / (up_scale * slope * width)
        i_pos = self.add_neuron(g_pos, u_shared, +amp * out_vec)
        i_neg = self.add_neuron(g_neg, u_shared, -amp * out_vec)
        return i_pos, i_neg

    def add_square(
        self,
        read_vec: torch.Tensor,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        input_scale: float = 1.0,
    ) -> tuple[int, int]:
        """Exact two-neuron SwiGLU/GeGLU squaring (Theorem 2).

        Computes sigma_Phi(+u)(+u) + sigma_Phi(-u)(-u) = u^2 identically for SiLU, GeLU, and GeLU_tanh,
        writing `scale * (<read_vec, y>)^2 * out_vec`.
        """
        if input_scale <= 0.0:
            raise ValueError("input_scale must be strictly positive.")
        d_vec = (scale / (input_scale * input_scale)) * out_vec
        i_pos = self.add_neuron(+input_scale * read_vec, +input_scale * read_vec, d_vec)
        i_neg = self.add_neuron(-input_scale * read_vec, -input_scale * read_vec, d_vec)
        return i_pos, i_neg

    def add_bilinear_product(
        self,
        x_vec: torch.Tensor,
        y_vec: torch.Tensor,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        balance_b: float = 1.0,
        input_scale: float = 1.0,
    ) -> tuple[int, int, int, int]:
        """Exact four-neuron scale-balanced bilinear product (Theorem 3).

        Computes 0.25 * [(b*x + b^{-1}*y)^2 - (b*x - b^{-1}*y)^2] = x * y identically,
        writing `scale * <x_vec, h> * <y_vec, h> * out_vec`.
        """
        if balance_b <= 0.0:
            raise ValueError("balance_b must be strictly positive.")
        bx = balance_b * x_vec
        by = (1.0 / balance_b) * y_vec
        p1, p2 = self.add_square(bx + by, out_vec, scale=+0.25 * scale, input_scale=input_scale)
        m1, m2 = self.add_square(bx - by, out_vec, scale=-0.25 * scale, input_scale=input_scale)
        return p1, p2, m1, m2

    def apply_neuron_gauge_rescaling(self, lambdas: torch.Tensor) -> None:
        """Apply Proposition 1 gauge rescaling (w_{u,i}, w_{d,i}) -> (lambda_i^{-1} w_{u,i}, lambda_i w_{d,i})."""
        lam = lambdas.to(device=self.device, dtype=torch.float32)
        if lam.shape != (self.ff_dim,):
            raise ValueError(f"Expected lambdas shape ({self.ff_dim},), got {tuple(lam.shape)}.")
        if bool((lam <= 0).any().item()):
            raise ValueError("Gauge rescaling factors must be strictly positive.")
        self.W_up.div_(lam.unsqueeze(1))
        self.W_down.mul_(lam.unsqueeze(0))

    @torch.inference_mode()
    def forward(
        self,
        y: torch.Tensor,
        activation: ActivationName = "silu",
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Execute bias-free gated-MLP expert forward pass in FP32 or simulated target dtype (e.g. BF16)."""
        wg, wu, wd = self.W_gate, self.W_up, self.W_down
        x = y.to(device=self.device)
        if dtype is not None:
            wg = wg.to(dtype)
            wu = wu.to(dtype)
            wd = wd.to(dtype)
            x = x.to(dtype)
        else:
            x = x.float()
        g = gated_activation(x @ wg.T, activation=activation)
        u = x @ wu.T
        return (g * u) @ wd.T


@torch.inference_mode()
def check_spectral_product_lower_bound(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    y: torch.Tensor,
    v_out: torch.Tensor,
    activation: ActivationName = "silu",
) -> dict[str, Any]:
    """Verify Proposition 3 (Spectral-Product Lower Bound) on a gated-MLP expert.

    Proposition 3 states that for any write amplitude A_out = |v_out^T F(y)| onto unit direction v_out:
      1) sigma_1(W_down) * sigma_1(W_up) >= A_out / (G_max * ||y||_2), where G_max = ||g(y)||_inf
         (reducing to A_out / ||y||_2 when gate activations are unit-bounded, G_max <= 1).
      2) sigma_1(W_down) * sigma_1(W_up) * sigma_1(W_gate) >= A_out / ||y||_2^2 unconditionally.
    """
    wg = W_gate.float()
    wu = W_up.float()
    wd = W_down.float()
    yv = y.float().reshape(-1)
    vo = v_out.float().reshape(-1)
    vo = vo / vo.norm().clamp_min(1e-12)

    y_norm = float(yv.norm().item())
    if y_norm <= 0.0:
        raise ValueError("Input vector y must be non-zero.")

    g_act = gated_activation(wg @ yv, activation=activation)
    u_act = wu @ yv
    out = wd @ (g_act * u_act)
    a_out = float(torch.abs(torch.dot(vo, out)).item())
    g_max = float(g_act.abs().max().item())

    s_down = float(torch.linalg.svdvals(wd)[0].item())
    s_up = float(torch.linalg.svdvals(wu)[0].item())
    s_gate = float(torch.linalg.svdvals(wg)[0].item())

    spec_prod_2 = s_down * s_up
    spec_prod_3 = s_down * s_up * s_gate

    rhs_gmax = a_out / max(g_max * y_norm, 1e-12)
    rhs_unit = a_out / y_norm
    rhs_triple = a_out / (y_norm * y_norm)

    tol = 1e-5 * max(1.0, spec_prod_2, rhs_gmax)
    tol3 = 1e-5 * max(1.0, spec_prod_3, rhs_triple)

    return {
        "amplitude_out": a_out,
        "input_norm": y_norm,
        "gate_inf_norm": g_max,
        "sigma1_down": s_down,
        "sigma1_up": s_up,
        "sigma1_gate": s_gate,
        "spectral_product_2": spec_prod_2,
        "lower_bound_gmax": rhs_gmax,
        "lower_bound_unit_gate": rhs_unit,
        "spectral_product_3": spec_prod_3,
        "lower_bound_triple": rhs_triple,
        "satisfies_gmax_bound": bool(spec_prod_2 + tol >= rhs_gmax),
        "satisfies_unit_gate_bound": bool((g_max > 1.0 + 1e-6) or (spec_prod_2 + tol >= rhs_unit)),
        "satisfies_triple_bound": bool(spec_prod_3 + tol3 >= rhs_triple),
    }
