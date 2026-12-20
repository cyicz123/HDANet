"""Lightweight causal temporal kernel frontends for HDANet M02 (``bs1``).

Scientific design note (Block 0 empirical audit):
    ``des_maps_wifi_fz15_sigma2_bs1.mat`` already carries a ``~30s`` sliding window
    and ``-14s`` peak lag relative to visual ``gt_total``. Strictly non-negative
    causal smoothing kernels (``fixed_uniform``, ``fixed_trunc_exp``,
    ``learned_softmax``) can only smooth/denoise and inevitably shift peak lag
    further negative (toward ``-14 - (K-1)/2``). Only unconstrained signed causal
    kernels (``learned_signed_fir`` and ``learned_signed_dw``) can learn positive
    and negative temporal differences for causal lead compensation.

All kernel variants accept ``(B, K, H, W)`` ordered **oldest to newest**
(channel ``0`` is ``t - K + 1``, channel ``K - 1`` is current time ``t``) and
output ``(B, 1, H, W)`` fed directly into an unmodified ``DetectionLeNet``.
"""

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.models.components.detection_lenet import DetectionLeNet

VALID_KERNEL_TYPES = (
    "identity",
    "fixed_uniform",
    "fixed_trunc_exp",
    "learned_softmax",
    "learned_signed_fir",
    "learned_signed_dw",
)

KERNEL_TYPE_TO_ID = {name: idx for idx, name in enumerate(VALID_KERNEL_TYPES)}
ID_TO_KERNEL_TYPE = {idx: name for idx, name in enumerate(VALID_KERNEL_TYPES)}

VALID_INIT_MODES = ("uniform", "recent")


def verify_kernel_contract_match(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    context: str = "",
) -> None:
    """Strictly verify two kernel contract dicts match; raise ``ValueError`` on mismatch."""
    prefix = f"{context}: " if context else ""
    mismatches: List[str] = []

    check_keys = (
        "kernel_type",
        "causal_k",
        "nonneg_output",
        "use_scale",
        "use_bias",
        "dw_hidden_channels",
    )
    for key in check_keys:
        if key in expected and key in actual and expected[key] != actual[key]:
            mismatches.append(f"{key} (expected={expected[key]!r}, got={actual[key]!r})")

    eff_type = expected.get("kernel_type", actual.get("kernel_type"))
    if eff_type == "fixed_trunc_exp" and "exp_tau" in expected and "exp_tau" in actual:
        exp_t = expected["exp_tau"]
        act_t = actual["exp_tau"]
        if exp_t is None or act_t is None:
            if exp_t != act_t:
                mismatches.append(f"exp_tau (expected={exp_t!r}, got={act_t!r})")
        elif not math.isclose(float(exp_t), float(act_t), rel_tol=1e-9, abs_tol=1e-12):
            mismatches.append(f"exp_tau (expected={exp_t!r}, got={act_t!r})")

    if mismatches:
        raise ValueError(
            f"{prefix}CausalTemporalKernel contract mismatch: " + "; ".join(mismatches)
        )


class CausalTemporalKernel(nn.Module):
    """Unified causal temporal frontend mapping ``(B, K, H, W) -> (B, 1, H, W)``.

    Supported ``kernel_type`` options:
      - ``"identity"``: zero trainable params, passes current frame ``x[:, -1:]``.
      - ``"fixed_uniform"``: zero trainable params, uniform buffer ``w_j = 1 / K``.
      - ``"fixed_trunc_exp"``: zero trainable params, truncated causal exponential
        buffer ``w_j proportional to exp(-j / tau)`` (``j=0`` is newest frame ``t``).
      - ``"learned_softmax"``: non-negative softmax temporal weights + optional scalar scale.
      - ``"learned_signed_fir"``: unconstrained signed causal FIR weights (init
        ``[0, ..., 0, 1]``) + optional scalar bias (init ``0.0``) for lead compensation.
      - ``"learned_signed_dw"``: lightweight 2-layer 1x1 + depthwise-separable signed
        residual branch (``Conv(K->H,1x1) -> GELU -> DWConv(H,3x3) -> Conv(H->1,1x1)``)
        with zero-initialized output layer and current-frame residual shortcut.
    """

    def __init__(
        self,
        causal_k: int = 1,
        kernel_type: str = "identity",
        exp_tau: float = 5.0,
        use_scale: bool = True,
        use_bias: bool = True,
        init_mode: str = "recent",
        nonneg_output: bool = False,
        dw_hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        if isinstance(causal_k, bool) or not isinstance(causal_k, int) or causal_k < 1:
            raise ValueError(f"causal_k must be a positive int, got {causal_k!r}.")
        if kernel_type not in VALID_KERNEL_TYPES:
            raise ValueError(
                f"Invalid kernel_type {kernel_type!r}. Expected one of {VALID_KERNEL_TYPES}."
            )
        if init_mode not in VALID_INIT_MODES:
            raise ValueError(
                f"Invalid init_mode {init_mode!r}. Expected one of {VALID_INIT_MODES}."
            )
        if kernel_type == "fixed_trunc_exp":
            if (
                isinstance(exp_tau, bool)
                or not isinstance(exp_tau, (int, float))
                or not math.isfinite(float(exp_tau))
                or float(exp_tau) <= 0.0
            ):
                raise ValueError(
                    f"exp_tau must be a finite positive float for fixed_trunc_exp, got {exp_tau!r}."
                )
        if (
            isinstance(dw_hidden_channels, bool)
            or not isinstance(dw_hidden_channels, int)
            or dw_hidden_channels < 1
        ):
            raise ValueError(
                f"dw_hidden_channels must be a positive int, got {dw_hidden_channels!r}."
            )

        self.causal_k = int(causal_k)
        self.kernel_type = str(kernel_type)
        self.exp_tau = float(exp_tau)
        self.use_scale = bool(use_scale)
        self.use_bias = bool(use_bias)
        self.init_mode = str(init_mode)
        self.nonneg_output = bool(nonneg_output)
        self.dw_hidden_channels = int(dw_hidden_channels)

        if self.kernel_type == "identity":
            pass
        elif self.kernel_type == "fixed_uniform":
            w = torch.full((self.causal_k,), 1.0 / self.causal_k, dtype=torch.float32)
            self.register_buffer("weights", w)
        elif self.kernel_type == "fixed_trunc_exp":
            # Compute in float64 to preserve precision before casting to float32.
            # Channel 0 is oldest (lag K-1); channel K-1 is current time t (lag 0).
            lags = torch.arange(self.causal_k - 1, -1, -1, dtype=torch.float64)
            raw = torch.exp(-lags / self.exp_tau)
            w = (raw / raw.sum()).to(torch.float32)
            self.register_buffer("weights", w)
        elif self.kernel_type == "learned_softmax":
            if self.init_mode == "uniform":
                logits_init = torch.zeros(self.causal_k, dtype=torch.float32)
            else:
                lags = torch.arange(self.causal_k - 1, -1, -1, dtype=torch.float32)
                denom = max(1.0, float(self.causal_k) / 4.0)
                logits_init = -lags / denom
            self.logits = nn.Parameter(logits_init)
            if self.use_scale:
                self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            else:
                self.register_parameter("scale", None)
        elif self.kernel_type == "learned_signed_fir":
            # Lossless identity initialization at step 0: [0, ..., 0, 1].
            w_init = torch.zeros(self.causal_k, dtype=torch.float32)
            w_init[-1] = 1.0
            self.weights = nn.Parameter(w_init)
            if self.use_bias:
                self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            else:
                self.register_parameter("bias", None)
        elif self.kernel_type == "learned_signed_dw":
            h = self.dw_hidden_channels
            self.pw_in = nn.Conv2d(self.causal_k, h, kernel_size=1, bias=True)
            self.act = nn.GELU()
            self.dw = nn.Conv2d(h, h, kernel_size=3, padding=1, groups=h, bias=True)
            self.pw_out = nn.Conv2d(h, 1, kernel_size=1, bias=True)
            # Zero-init final projection so step 0 is an exact identity on x[:, -1:].
            nn.init.zeros_(self.pw_out.weight)
            nn.init.zeros_(self.pw_out.bias)

        # Pure-tensor non-trainable signature buffers (weights_only=True safe, 0 trainable params).
        sig_vals = [
            KERNEL_TYPE_TO_ID[self.kernel_type],
            self.causal_k,
            int(self.nonneg_output),
            int(self.use_scale),
            int(self.use_bias),
            self.dw_hidden_channels,
        ]
        self.register_buffer("_kernel_signature", torch.tensor(sig_vals, dtype=torch.int64))
        tau_val = float(self.exp_tau) if self.kernel_type == "fixed_trunc_exp" else float("nan")
        self.register_buffer("_kernel_exp_tau", torch.tensor([tau_val], dtype=torch.float64))
        self._register_load_state_dict_pre_hook(self._verify_state_dict_signature)

    def _verify_state_dict_signature(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        sig_key = f"{prefix}_kernel_signature"
        tau_key = f"{prefix}_kernel_exp_tau"
        if sig_key not in state_dict or tau_key not in state_dict:
            raise ValueError(
                f"CausalTemporalKernel checkpoint missing contract signature buffers "
                f"({sig_key!r}, {tau_key!r}); refusing unchecked load into "
                f"{self.export_kernel_contract()!r}."
            )
        actual_sig = state_dict[sig_key].detach().cpu().to(torch.int64).view(-1)
        expected_sig = self._kernel_signature.detach().cpu().to(torch.int64).view(-1)
        if actual_sig.shape != expected_sig.shape or not torch.equal(actual_sig, expected_sig):
            def _fmt(t: torch.Tensor) -> str:
                if t.numel() != 6:
                    return str(t.tolist())
                kt_name = ID_TO_KERNEL_TYPE.get(int(t[0].item()), f"id={int(t[0].item())}")
                return (
                    f"kernel_type={kt_name!r}, causal_k={int(t[1].item())}, "
                    f"nonneg_output={bool(t[2].item())}, use_scale={bool(t[3].item())}, "
                    f"use_bias={bool(t[4].item())}, dw_hidden_channels={int(t[5].item())}"
                )

            raise ValueError(
                f"CausalTemporalKernel state_dict signature mismatch: "
                f"checkpoint ({_fmt(actual_sig)}) != module ({_fmt(expected_sig)})."
            )

        actual_tau = float(state_dict[tau_key].detach().cpu().to(torch.float64).view(-1)[0].item())
        if self.kernel_type == "fixed_trunc_exp":
            if not math.isfinite(actual_tau) or not math.isclose(
                actual_tau, self.exp_tau, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    f"CausalTemporalKernel exp_tau mismatch in state_dict: "
                    f"checkpoint exp_tau={actual_tau!r} != module exp_tau={self.exp_tau!r}."
                )
        elif not math.isnan(actual_tau):
            raise ValueError(
                f"CausalTemporalKernel exp_tau mismatch in state_dict: "
                f"expected NaN for kernel_type={self.kernel_type!r}, got {actual_tau!r}."
            )

    def export_kernel_contract(self) -> Dict[str, Any]:
        """Return pure Python primitive contract identifying this kernel configuration."""
        return {
            "kernel_type": self.kernel_type,
            "causal_k": int(self.causal_k),
            "exp_tau": float(self.exp_tau) if self.kernel_type == "fixed_trunc_exp" else None,
            "use_scale": bool(self.use_scale),
            "use_bias": bool(self.use_bias),
            "init_mode": str(self.init_mode),
            "nonneg_output": bool(self.nonneg_output),
            "dw_hidden_channels": int(self.dw_hidden_channels),
        }

    def _effective_linear_weights(self) -> torch.Tensor:
        """Return effective 1D temporal weights ordered oldest -> newest (linear kernels)."""
        if self.kernel_type == "identity":
            ref_device = next(self.parameters(), None)
            device = ref_device.device if ref_device is not None else torch.device("cpu")
            w = torch.zeros(self.causal_k, dtype=torch.float32, device=device)
            w[-1] = 1.0
            return w
        if self.kernel_type in ("fixed_uniform", "fixed_trunc_exp"):
            return self.weights
        if self.kernel_type == "learned_softmax":
            w = F.softmax(self.logits, dim=0)
            if self.use_scale and self.scale is not None:
                w = w * self.scale
            return w
        if self.kernel_type == "learned_signed_fir":
            return self.weights
        raise RuntimeError(f"_effective_linear_weights not defined for {self.kernel_type!r}.")

    def _dw_linearized_weights(self) -> torch.Tensor:
        """Effective linearized temporal channel sensitivity for ``learned_signed_dw``."""
        h = self.dw_hidden_channels
        k = self.causal_k
        w_out = self.pw_out.weight.detach().view(h)  # (H,)
        dw_sum = self.dw.weight.detach().sum(dim=(-2, -1)).view(h)  # (H,)
        w_in = self.pw_in.weight.detach().view(h, k)  # (H, K)
        eff = ((w_out * dw_sum).unsqueeze(1) * w_in).sum(dim=0).clone()
        eff[-1] = eff[-1] + 1.0  # current-frame residual shortcut
        return eff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate causal WiFi stack ``(B, K, H, W)`` into ``(B, 1, H, W)``."""
        if x.ndim != 4:
            raise ValueError(
                f"CausalTemporalKernel expects 4D input (B, K, H, W), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.causal_k:
            raise ValueError(
                f"CausalTemporalKernel expected channel count K={self.causal_k}, "
                f"got shape {tuple(x.shape)}."
            )

        if self.kernel_type == "identity":
            out = x if self.causal_k == 1 else x[:, -1:, :, :]
        elif self.kernel_type in ("fixed_uniform", "fixed_trunc_exp"):
            w = self.weights.to(dtype=x.dtype, device=x.device).view(1, self.causal_k, 1, 1)
            out = (x * w).sum(dim=1, keepdim=True)
        elif self.kernel_type == "learned_softmax":
            w_norm = F.softmax(self.logits, dim=0)
            if self.use_scale and self.scale is not None:
                w = w_norm * self.scale
            else:
                w = w_norm
            out = (x * w.to(dtype=x.dtype).view(1, self.causal_k, 1, 1)).sum(dim=1, keepdim=True)
        elif self.kernel_type == "learned_signed_fir":
            w = self.weights.to(dtype=x.dtype).view(1, self.causal_k, 1, 1)
            out = (x * w).sum(dim=1, keepdim=True)
            if self.use_bias and self.bias is not None:
                out = out + self.bias.to(dtype=x.dtype)
        elif self.kernel_type == "learned_signed_dw":
            residual = x[:, -1:, :, :]
            h = self.act(self.pw_in(x))
            h = self.dw(h)
            out = residual + self.pw_out(h)
        else:
            raise RuntimeError(f"Unsupported kernel_type: {self.kernel_type!r}")

        if self.nonneg_output:
            out = F.relu(out)
        return out

    def l2_reg_loss(self) -> torch.Tensor:
        """Return L2 regularization penalty for trainable kernel parameters."""
        if self.kernel_type == "learned_softmax":
            return torch.sum(self.logits**2)
        if self.kernel_type == "learned_signed_fir":
            return torch.sum(self.weights**2)
        if self.kernel_type == "learned_signed_dw":
            return (
                torch.sum(self.pw_in.weight**2)
                + torch.sum(self.dw.weight**2)
                + torch.sum(self.pw_out.weight**2)
            )
        buf = getattr(self, "weights", None)
        device = buf.device if isinstance(buf, torch.Tensor) else torch.device("cpu")
        return torch.tensor(0.0, dtype=torch.float32, device=device)

    def num_trainable_parameters(self) -> int:
        """Return count of trainable (``requires_grad=True``) parameters."""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def export_kernel_weights(self) -> List[float]:
        """Export temporal weights ordered oldest-to-newest ``[t-K+1 .. t]`` as ``list[float]``."""
        with torch.no_grad():
            if self.kernel_type == "identity":
                out = [0.0] * self.causal_k
                out[-1] = 1.0
                return out
            if self.kernel_type == "learned_signed_dw":
                return [float(v) for v in self._dw_linearized_weights().cpu().tolist()]
            return [float(v) for v in self._effective_linear_weights().detach().cpu().tolist()]

    def export_kernel_info(self) -> Dict[str, Any]:
        """Export JSON-serializable metadata describing the kernel and current weights."""
        with torch.no_grad():
            info: Dict[str, Any] = {
                "kernel_type": self.kernel_type,
                "causal_k": self.causal_k,
                "exp_tau": self.exp_tau if self.kernel_type == "fixed_trunc_exp" else None,
                "init_mode": self.init_mode if self.kernel_type == "learned_softmax" else None,
                "nonneg_output": self.nonneg_output,
                "num_trainable_params": self.num_trainable_parameters(),
                "effective_weights": self.export_kernel_weights(),
                "is_linear": self.kernel_type != "learned_signed_dw",
            }
            if self.kernel_type == "learned_softmax":
                w_norm = F.softmax(self.logits, dim=0).detach().cpu().tolist()
                info["normalized_weights"] = [float(v) for v in w_norm]
                info["scale"] = float(self.scale.detach().cpu().item()) if self.scale is not None else 1.0
                info["bias"] = None
            elif self.kernel_type == "learned_signed_fir":
                info["normalized_weights"] = None
                info["scale"] = None
                info["bias"] = float(self.bias.detach().cpu().item()) if self.bias is not None else 0.0
            elif self.kernel_type in ("fixed_uniform", "fixed_trunc_exp"):
                w_list = self.export_kernel_weights()
                info["normalized_weights"] = w_list
                info["scale"] = 1.0
                info["bias"] = None
            elif self.kernel_type == "learned_signed_dw":
                info["dw_hidden_channels"] = self.dw_hidden_channels
                info["weight_export_note"] = (
                    "linearized effective channel sensitivity (residual + pw_out * sum(dw) * pw_in)"
                )
            else:
                info["normalized_weights"] = self.export_kernel_weights()
                info["scale"] = 1.0
                info["bias"] = None
            return info


class CausalWifiNet(nn.Module):
    """Unimodal WiFi network chaining ``CausalTemporalKernel`` into unmodified ``DetectionLeNet``."""

    def __init__(
        self,
        causal_kernel: CausalTemporalKernel,
        lenet: Optional[DetectionLeNet] = None,
        output_size: int = 5,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.causal_kernel = causal_kernel
        self.lenet = lenet if lenet is not None else DetectionLeNet(
            output_size=output_size, use_attention=use_attention
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_wifi = self.causal_kernel(x)
        return self.lenet(eff_wifi)

    def export_kernel_weights(self) -> List[float]:
        return self.causal_kernel.export_kernel_weights()

    def export_kernel_info(self) -> Dict[str, Any]:
        return self.causal_kernel.export_kernel_info()
