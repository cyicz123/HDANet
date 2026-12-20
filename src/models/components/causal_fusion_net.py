"""Lightweight causal-kernel wrapper around unmodified ``FusionNet`` for HDANet M02."""

import copy
import math
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from src.models.components.causal_temporal_kernel import CausalTemporalKernel
from src.models.components.fusion_net import FusionNet
from src.models.components.pretrained_utils import (
    _AuthorCompatPickleModule,
    freeze_module,
    load_pretrained_state_dict,
)
from src.utils import RankedLogger


class CausalFusionNet(nn.Module):
    """Wrap unmodified ``FusionNet`` with a ``CausalTemporalKernel`` frontend.

    Input WiFi stacks shaped ``(B, K, 140, 80)`` pass through ``causal_kernel``
    to produce ``(B, 1, 140, 80)`` which is fed directly into the untouched
    ``FusionNet`` (original ``DetectionLeNet`` + 3V ``DetectionResNet34`` + TSD/MLP).

    Strict freeze/eval locks:
      - ``video`` ResNet backbones and WiFi ``DetectionLeNet`` stay frozen and
        locked in ``.eval()`` mode across ``train(True)`` calls when configured.
      - ``causal_kernel`` is locked in ``.eval()`` with ``requires_grad=False``
        when ``freeze_kernel=True`` (default), or fine-tuned end-to-end when
        ``freeze_kernel=False`` while keeping ``DetectionLeNet`` and ResNets
        strictly frozen in ``.eval()``.
    """

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
        causal_k: int = 1,
        kernel_type: str = "identity",
        exp_tau: float = 5.0,
        use_scale: bool = True,
        use_bias: bool = True,
        init_mode: str = "recent",
        kernel_nonneg_output: bool = False,
        dw_hidden_channels: int = 32,
        freeze_kernel: bool = True,
        wifi_pretrain_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.log = RankedLogger(self.__class__.__name__)

        wifi_cfg = copy.deepcopy(dict(wifi_config))
        video_cfg = copy.deepcopy(dict(video_config))
        fusion_cfg = copy.deepcopy(dict(fusion_config))

        resolved_wifi_ckpt = (
            wifi_pretrain_path if wifi_pretrain_path is not None else wifi_cfg.get("pretrained_path")
        )
        self._wifi_pretrained_path = resolved_wifi_ckpt
        self._wifi_expected_split_protocol = wifi_cfg.get("expected_split_protocol")
        self._video_pretrained_list = list(video_cfg.get("pretrained_list") or [])
        self._video_expected_split_protocol = video_cfg.get("expected_split_protocol")

        self.causal_k = int(causal_k)
        self.kernel_type = str(kernel_type)
        self.exp_tau = float(exp_tau)
        self.kernel_nonneg_output = bool(kernel_nonneg_output)
        self._freeze_kernel = bool(freeze_kernel)

        self.causal_kernel = CausalTemporalKernel(
            causal_k=self.causal_k,
            kernel_type=self.kernel_type,
            exp_tau=self.exp_tau,
            use_scale=use_scale,
            use_bias=use_bias,
            init_mode=init_mode,
            nonneg_output=self.kernel_nonneg_output,
            dw_hidden_channels=dw_hidden_channels,
        )

        # Defer WiFi weight loading to strict composite/compatibility loader below
        # so we can validate kernel_type/causal_k/exp_tau metadata and restore both
        # causal_kernel and unmodified DetectionLeNet cleanly.
        wifi_cfg_for_base = dict(wifi_cfg)
        wifi_cfg_for_base["pretrained_path"] = None
        self.fusion_net = FusionNet(
            wifi_config=wifi_cfg_for_base,
            video_config=video_cfg,
            fusion_config=fusion_cfg,
        )

        self._freeze_wifi = bool(self.fusion_net._freeze_wifi)
        self._freeze_video = bool(self.fusion_net._freeze_video)
        self.fusion_video_scheme = int(self.fusion_net.fusion_video_scheme)
        self.video_list = list(self.fusion_net.video_list)
        self.output_size = int(self.fusion_net.output_size)

        if resolved_wifi_ckpt:
            self._load_causal_wifi_checkpoint(
                ckpt_path=str(resolved_wifi_ckpt),
                use_attention=bool(wifi_cfg.get("use_attention", True)),
                expected_split_protocol=self._wifi_expected_split_protocol,
            )

        if self._freeze_wifi:
            freeze_module(self.fusion_net.lenet)
        if self._freeze_video:
            for resnet in self.fusion_net.resnet_models:
                freeze_module(resnet)
        if self._freeze_kernel:
            freeze_module(self.causal_kernel)

    @property
    def lenet(self) -> nn.Module:
        return self.fusion_net.lenet

    @property
    def resnet_models(self) -> nn.ModuleList:
        return self.fusion_net.resnet_models

    def _load_causal_wifi_checkpoint(
        self,
        ckpt_path: str,
        use_attention: bool,
        expected_split_protocol: Optional[str],
    ) -> None:
        """Load matching causal WiFi pretraining checkpoint with strict metadata guards."""
        import os

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Causal WiFi pretrained checkpoint not found: {ckpt_path}"
            )

        ckpt = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
            pickle_module=_AuthorCompatPickleModule,
        )
        if expected_split_protocol:
            actual_protocol = ckpt.get("split_protocol") if isinstance(ckpt, dict) else None
            if actual_protocol != expected_split_protocol:
                raise RuntimeError(
                    f"Split protocol mismatch for causal WiFi checkpoint {ckpt_path}: "
                    f"expected {expected_split_protocol!r}, got {actual_protocol!r}."
                )

        has_causal_keys = isinstance(ckpt, dict) and (
            "kernel_state_dict" in ckpt or "wifi_backbone_state_dict" in ckpt
        )
        if has_causal_keys:
            ckpt_kernel_type = ckpt.get("kernel_type")
            ckpt_causal_k = ckpt.get("causal_k")
            if ckpt_kernel_type is not None and str(ckpt_kernel_type) != self.kernel_type:
                raise ValueError(
                    f"Causal WiFi checkpoint kernel_type mismatch for {ckpt_path}: "
                    f"expected {self.kernel_type!r}, got {ckpt_kernel_type!r}."
                )
            if ckpt_causal_k is not None and int(ckpt_causal_k) != self.causal_k:
                raise ValueError(
                    f"Causal WiFi checkpoint causal_k mismatch for {ckpt_path}: "
                    f"expected {self.causal_k}, got {ckpt_causal_k!r}."
                )
            if "kernel_nonneg_output" in ckpt:
                ckpt_nonneg = bool(ckpt["kernel_nonneg_output"])
                if ckpt_nonneg != self.kernel_nonneg_output:
                    raise ValueError(
                        f"Causal WiFi checkpoint kernel_nonneg_output mismatch for {ckpt_path}: "
                        f"expected {self.kernel_nonneg_output}, got {ckpt_nonneg}."
                    )
            if self.kernel_type == "fixed_trunc_exp" and ckpt.get("exp_tau") is not None:
                ckpt_tau = float(ckpt["exp_tau"])
                if not math.isclose(ckpt_tau, self.exp_tau, rel_tol=1e-6, abs_tol=1e-8):
                    raise ValueError(
                        f"Causal WiFi checkpoint exp_tau mismatch for {ckpt_path}: "
                        f"expected {self.exp_tau}, got {ckpt_tau}."
                    )

            kernel_sd = ckpt.get("kernel_state_dict")
            backbone_sd = ckpt.get("wifi_backbone_state_dict")
            if kernel_sd is None or backbone_sd is None:
                raise ValueError(
                    f"Incomplete causal WiFi checkpoint {ckpt_path}: expected both "
                    f"'kernel_state_dict' and 'wifi_backbone_state_dict'."
                )
            self.causal_kernel.load_state_dict(kernel_sd, strict=True)
            self.fusion_net.lenet.load_state_dict(backbone_sd, strict=True)
            self.log.info(
                f"Loaded causal WiFi checkpoint ({self.kernel_type}, K={self.causal_k}) from: {ckpt_path}"
            )
            return

        # Standard non-causal DetectionLeNet checkpoint is only permitted for identity K=1.
        if self.kernel_type != "identity" or self.causal_k != 1:
            raise ValueError(
                f"Refusing to load non-causal WiFi checkpoint {ckpt_path} into "
                f"CausalFusionNet(kernel_type={self.kernel_type!r}, causal_k={self.causal_k}). "
                f"Provide a matching causal pretraining checkpoint with 'kernel_state_dict' "
                f"and 'wifi_backbone_state_dict'."
            )
        required_prefixes = ("conv1.", "conv2.", "tse.") if use_attention else ("conv1.", "conv2.")
        load_pretrained_state_dict(
            self.fusion_net.lenet,
            ckpt_path,
            required_prefixes=required_prefixes,
            expected_split_protocol=expected_split_protocol,
        )
        self.log.info(f"Loaded identity K=1 WiFi backbone from: {ckpt_path}")

    def train(self, mode: bool = True) -> "CausalFusionNet":
        """Keep frozen WiFi/Video backbones (and optionally causal kernel) locked in eval mode."""
        super().train(mode)
        self.fusion_net.train(mode)
        if self._freeze_wifi:
            self.fusion_net.lenet.eval()
        if self._freeze_video:
            for resnet in self.fusion_net.resnet_models:
                resnet.eval()
        if self._freeze_kernel:
            self.causal_kernel.eval()
        return self

    def forward(self, x: Any) -> torch.Tensor:
        """Apply ``causal_kernel`` to WiFi stack ``(B, K, 140, 80)`` then forward ``FusionNet``."""
        wifi_stack, video_data = x
        eff_wifi = self.causal_kernel(wifi_stack)
        return self.fusion_net((eff_wifi, video_data))

    def export_kernel_weights(self) -> List[float]:
        return self.causal_kernel.export_kernel_weights()

    def export_kernel_info(self) -> Dict[str, Any]:
        return self.causal_kernel.export_kernel_info()

    def export_kernel_contract(self) -> Dict[str, Any]:
        return self.causal_kernel.export_kernel_contract()
