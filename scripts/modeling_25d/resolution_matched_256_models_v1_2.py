#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A5AF controlled-ablation models v1.2.

Corrections relative to the invalid v1 implementation:
- 17 independent output heads (ModuleList), matching the locked protocol.
- P256 scale-gate input is GAP(concat(F0, N-F0, R-F0)), matching the lock.
- B1/B2 and B3/P256 exact initial-equivalence contracts are preserved.

This file defines only local model topology and loss primitives. It does not
perform training, inference, Test access, Git operations, or Dataset writes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import efficientnet_b3

FEATURE_DIM = 1536
PROJECTION_DIM = 512
ATTENTION_DIM = 128
OUTPUTS = 17
FIVE_OFFSETS = (-2, -1, 0, 1, 2)

TARGET_ORDER = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "mosaic_attenuation",
]

def cpu_state(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}

def first_conv(module: nn.Module) -> Tuple[str, nn.Conv2d]:
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d):
            return name, child
    raise RuntimeError("No Conv2d found.")

def replace_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)

def make_five_channel_equivalent(backbone: nn.Module) -> nn.Module:
    """Expand EfficientNet-B3 first conv 3->5 without changing initial logits.

    New input channels:
      0 z-2 = zero
      1 z-1 = old channel 0
      2 z   = old channel 1
      3 z+1 = old channel 2
      4 z+2 = zero
    """
    name, old = first_conv(backbone)
    if old.in_channels != 3 or old.groups != 1:
        raise RuntimeError(f"Unexpected first convolution: {old}")
    new = nn.Conv2d(
        5,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=(old.bias is not None),
        padding_mode=old.padding_mode,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, 1:4].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    replace_module(backbone, name, new)
    return backbone

class IndependentGatedAttentionMIL(nn.Module):
    """Examination-level gated Attention-MIL with 17 independent heads."""
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(FEATURE_DIM, PROJECTION_DIM)
        self.attention_v = nn.Linear(PROJECTION_DIM, ATTENTION_DIM)
        self.attention_u = nn.Linear(PROJECTION_DIM, ATTENTION_DIM)
        self.attention_w = nn.Linear(ATTENTION_DIM, 1)
        self.heads = nn.ModuleList(
            [nn.Linear(PROJECTION_DIM, 1) for _ in range(OUTPUTS)]
        )

    def forward(
        self,
        features: torch.Tensor,
        bag_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or features.shape[-1] != FEATURE_DIM:
            raise RuntimeError(
                f"Expected [B,K,{FEATURE_DIM}], got {tuple(features.shape)}"
            )
        b, k, _ = features.shape
        if bag_mask is None:
            bag_mask = torch.ones((b, k), dtype=torch.bool, device=features.device)
        if bag_mask.shape != (b, k) or not bag_mask.any(dim=1).all():
            raise RuntimeError("Invalid or empty bag mask.")

        h = torch.relu(self.projection(features))
        a = self.attention_w(
            torch.tanh(self.attention_v(h))
            * torch.sigmoid(self.attention_u(h))
        ).squeeze(-1)
        a = a.masked_fill(~bag_mask, torch.finfo(a.dtype).min)
        w = torch.softmax(a, dim=1)
        pooled = torch.sum(w.unsqueeze(-1) * h, dim=1)
        logits = torch.cat([head(pooled) for head in self.heads], dim=1)
        return logits, w

def run_feature_blocks(blocks: nn.Module, x: torch.Tensor, use_gradient_checkpointing: bool) -> torch.Tensor:
    for block in blocks:
        if use_gradient_checkpointing and torch.is_grad_enabled():
            x = checkpoint(block, x, use_reentrant=False)
        else:
            x = block(x)
    return x

class StackedEfficientNetEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, input_channels: int) -> None:
        super().__init__()
        if input_channels not in (3, 5):
            raise ValueError(input_channels)
        self.backbone = backbone
        self.input_channels = input_channels

    def forward(self, x: torch.Tensor, use_gradient_checkpointing: bool = False) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 5:
            raise RuntimeError(f"Expected [N,5,H,W], got {tuple(x.shape)}")
        if self.input_channels == 3:
            x = x[:, 1:4]
        y = run_feature_blocks(self.backbone.features, x, use_gradient_checkpointing)
        y = self.backbone.avgpool(y)
        y = torch.flatten(y, 1)
        if y.shape[-1] != FEATURE_DIM:
            raise RuntimeError(f"Unexpected feature dim: {tuple(y.shape)}")
        return y

class SharedStemMeanFusionEncoder(nn.Module):
    def __init__(self, stem: nn.Module, trunk: nn.Module, avgpool: nn.Module) -> None:
        super().__init__()
        self.stem = stem
        self.trunk = trunk
        self.avgpool = avgpool

    def stem_five(self, x: torch.Tensor, use_gradient_checkpointing: bool = False) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 5:
            raise RuntimeError(f"Expected [N,5,H,W], got {tuple(x.shape)}")
        n, _, h, w = x.shape
        rgb = x.unsqueeze(2).expand(n, 5, 3, h, w).reshape(n * 5, 3, h, w)
        f = run_feature_blocks(self.stem, rgb, use_gradient_checkpointing)
        return f.reshape(n, 5, *f.shape[1:])

    def trunk_pool(self, f: torch.Tensor, use_gradient_checkpointing: bool = False) -> torch.Tensor:
        y = run_feature_blocks(self.trunk, f, use_gradient_checkpointing)
        y = self.avgpool(y)
        y = torch.flatten(y, 1)
        if y.shape[-1] != FEATURE_DIM:
            raise RuntimeError(f"Unexpected feature dim: {tuple(y.shape)}")
        return y

    def forward(self, x: torch.Tensor, use_gradient_checkpointing: bool = False) -> torch.Tensor:
        fs = self.stem_five(x, use_gradient_checkpointing)
        return self.trunk_pool(fs.mean(dim=1), use_gradient_checkpointing)

class A5AFFusion(nn.Module):
    """Fixed-index center-referenced near/far adaptive fusion.

    Relation scorer:
      GAP(concat(F0, Fi, Fi-F0, abs(Fi-F0))) -> scalar

    Scale scorer:
      GAP(concat(F0, N-F0, R-F0)) -> center/near/far logits

    No arbitrary hidden width is introduced.
    """
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.relation_scorer = nn.Linear(4 * self.channels, 1)
        self.scale_scorer = nn.Linear(3 * self.channels, 3)
        self.reset_equivalent_to_mean()

    def reset_equivalent_to_mean(self) -> None:
        with torch.no_grad():
            self.relation_scorer.weight.zero_()
            self.relation_scorer.bias.zero_()
            self.scale_scorer.weight.zero_()
            probs = torch.tensor(
                [0.2, 0.4, 0.4],
                dtype=self.scale_scorer.bias.dtype,
                device=self.scale_scorer.bias.device,
            )
            self.scale_scorer.bias.copy_(torch.log(probs))

    def relation_logits(self, f0: torch.Tensor, fi: torch.Tensor) -> torch.Tensor:
        r = torch.cat([f0, fi, fi - f0, torch.abs(fi - f0)], dim=1)
        r = F.adaptive_avg_pool2d(r, 1).flatten(1)
        return self.relation_scorer(r).squeeze(-1)

    def forward(
        self, fs: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if fs.ndim != 5 or fs.shape[1] != 5 or fs.shape[2] != self.channels:
            raise RuntimeError(f"Expected [N,5,C,h,w], got {tuple(fs.shape)}")

        f_m2, f_m1, f0, f_p1, f_p2 = [fs[:, i] for i in range(5)]

        near_logits = torch.stack(
            [self.relation_logits(f0, f_m1), self.relation_logits(f0, f_p1)],
            dim=1,
        )
        far_logits = torch.stack(
            [self.relation_logits(f0, f_m2), self.relation_logits(f0, f_p2)],
            dim=1,
        )

        near_w = torch.softmax(near_logits, dim=1)
        far_w = torch.softmax(far_logits, dim=1)

        near = (
            near_w[:, 0, None, None, None] * f_m1
            + near_w[:, 1, None, None, None] * f_p1
        )
        far = (
            far_w[:, 0, None, None, None] * f_m2
            + far_w[:, 1, None, None, None] * f_p2
        )

        scale_input = torch.cat([f0, near - f0, far - f0], dim=1)
        scale_input = F.adaptive_avg_pool2d(scale_input, 1).flatten(1)
        scale_w = torch.softmax(self.scale_scorer(scale_input), dim=1)

        alpha_near = scale_w[:, 1, None, None, None]
        alpha_far = scale_w[:, 2, None, None, None]
        fused = f0 + alpha_near * (near - f0) + alpha_far * (far - f0)

        return fused, {
            "near_weights": near_w,
            "far_weights": far_w,
            "scale_weights": scale_w,
        }

class A5AFEncoder(SharedStemMeanFusionEncoder):
    def __init__(
        self,
        stem: nn.Module,
        trunk: nn.Module,
        avgpool: nn.Module,
        stem_channels: int,
    ) -> None:
        super().__init__(stem, trunk, avgpool)
        self.fusion = A5AFFusion(stem_channels)

    def forward(
        self, x: torch.Tensor, use_gradient_checkpointing: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        fs = self.stem_five(x, use_gradient_checkpointing)
        fused, aux = self.fusion(fs)
        return self.trunk_pool(fused, use_gradient_checkpointing), aux

class StudyModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        mil: IndependentGatedAttentionMIL,
        arm: str,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mil = mil
        self.arm = arm

    def set_deterministic_train_mode(self) -> None:
        # All affine/backbone weights remain trainable. Eval behavior freezes
        # BatchNorm running statistics and disables stochastic depth so exact
        # first/second-pass recomputation is valid.
        self.eval()

    def forward(
        self,
        x: torch.Tensor,
        bag_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        use_gradient_checkpointing: bool = False,
    ):
        squeeze = False
        if x.ndim == 4:
            x = x.unsqueeze(0)
            squeeze = True
        if x.ndim != 5 or x.shape[2] != 5:
            raise RuntimeError(f"Expected [B,K,5,H,W], got {tuple(x.shape)}")

        b, k, c, h, w = x.shape
        flat = x.reshape(b * k, c, h, w)
        aux = {}

        if isinstance(self.encoder, A5AFEncoder):
            f, aux_flat = self.encoder(flat, use_gradient_checkpointing=use_gradient_checkpointing)
            aux = {
                key: value.reshape(b, k, *value.shape[1:])
                for key, value in aux_flat.items()
            }
        else:
            f = self.encoder(flat, use_gradient_checkpointing=use_gradient_checkpointing)

        f = f.reshape(b, k, FEATURE_DIM)
        logits, attention = self.mil(f, bag_mask)

        if squeeze:
            logits = logits[0]
            attention = attention[0]
            aux = {k_: v[0] for k_, v in aux.items()}

        if return_aux:
            return logits, attention, aux
        return logits, attention

def _base_from_state(base_state: Dict[str, torch.Tensor]) -> nn.Module:
    base = efficientnet_b3(weights=None)
    base.load_state_dict(base_state, strict=True)
    return base

def make_common_mil_state(seed: int = 42017) -> Dict[str, torch.Tensor]:
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        return cpu_state(IndependentGatedAttentionMIL())
    finally:
        torch.random.set_rng_state(state)

def make_b1_b2_pair(
    base_state: Dict[str, torch.Tensor],
    mil_state: Dict[str, torch.Tensor],
) -> Tuple[StudyModel, StudyModel]:
    b1_base = _base_from_state(base_state)
    b1_mil = IndependentGatedAttentionMIL()
    b1_mil.load_state_dict(mil_state, strict=True)
    b1 = StudyModel(StackedEfficientNetEncoder(b1_base, 3), b1_mil, "B1")

    b2_base = make_five_channel_equivalent(_base_from_state(base_state))
    b2_mil = IndependentGatedAttentionMIL()
    b2_mil.load_state_dict(mil_state, strict=True)
    b2 = StudyModel(StackedEfficientNetEncoder(b2_base, 5), b2_mil, "B2")
    return b1, b2

def _split_base(base_state: Dict[str, torch.Tensor]):
    base = _base_from_state(base_state)
    children = list(base.features.children())
    if len(children) < 4:
        raise RuntimeError("Unexpected EfficientNet feature topology.")
    stem = nn.Sequential(*children[:3])
    trunk = nn.Sequential(*children[3:])

    stem_channels = None
    for mod in reversed(list(stem.modules())):
        if hasattr(mod, "out_channels"):
            try:
                stem_channels = int(mod.out_channels)
                break
            except Exception:
                pass
    if stem_channels is None:
        raise RuntimeError("Could not resolve shallow-stem output channels.")

    return stem, trunk, base.avgpool, stem_channels

def make_b3_p256_pair(
    base_state: Dict[str, torch.Tensor],
    mil_state: Dict[str, torch.Tensor],
) -> Tuple[StudyModel, StudyModel]:
    stem, trunk, pool, channels = _split_base(base_state)
    b3_mil = IndependentGatedAttentionMIL()
    b3_mil.load_state_dict(mil_state, strict=True)
    b3 = StudyModel(
        SharedStemMeanFusionEncoder(stem, trunk, pool),
        b3_mil,
        "B3",
    )

    p_stem, p_trunk, p_pool, p_channels = _split_base(base_state)
    if p_channels != channels:
        raise RuntimeError("Stem channel inconsistency.")
    p_mil = IndependentGatedAttentionMIL()
    p_mil.load_state_dict(mil_state, strict=True)
    p = StudyModel(
        A5AFEncoder(p_stem, p_trunk, p_pool, p_channels),
        p_mil,
        "P256",
    )

    # Explicit paired-state copy for auditable exact equivalence.
    p.encoder.stem.load_state_dict(b3.encoder.stem.state_dict(), strict=True)
    p.encoder.trunk.load_state_dict(b3.encoder.trunk.state_dict(), strict=True)
    p.mil.load_state_dict(b3.mil.state_dict(), strict=True)
    p.encoder.fusion.reset_equivalent_to_mean()
    return b3, p

def compute_effective_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    supervision_masks: torch.Tensor,
    policy_by_target: Dict[str, Dict[str, Any]],
    pu_weight: float,
):
    """Target-wise canonical masked-BCE + nnPU objective."""
    if logits.shape != labels.shape or logits.shape != supervision_masks.shape:
        raise RuntimeError("Loss tensor shape mismatch.")

    bce_losses = []
    pu_losses = []
    active_bce = []
    active_pu = []

    for j, target in enumerate(TARGET_ORDER):
        policy = policy_by_target[target]
        mode = policy["loss_mode"]
        z = logits[:, j]
        y = labels[:, j]
        m = supervision_masks[:, j] > 0.5

        if mode == "masked_bce":
            if not m.any():
                continue
            pw = torch.tensor(
                float(policy["positive_class_weight"]),
                dtype=logits.dtype,
                device=logits.device,
            )
            loss = F.binary_cross_entropy_with_logits(
                z[m], y[m], pos_weight=pw, reduction="mean"
            )
            bce_losses.append(loss)
            active_bce.append(target)

        elif mode == "nnpu":
            positive = m & (y > 0.5)
            unlabeled = ~m
            if not (positive.any() and unlabeled.any()):
                continue

            zp = z[positive]
            zu = z[unlabeled]
            pi = torch.tensor(
                float(policy["pu_class_prior"]),
                dtype=logits.dtype,
                device=logits.device,
            )
            positive_risk = pi * F.softplus(-zp).mean()
            negative_risk = (
                F.softplus(zu).mean()
                - pi * F.softplus(zp).mean()
            )
            loss = positive_risk + torch.clamp(negative_risk, min=0.0)
            pu_losses.append(loss)
            active_pu.append(target)

        else:
            raise RuntimeError(f"Unsupported active loss mode: {mode}")

    if not bce_losses:
        raise RuntimeError("Effective batch has no active masked-BCE target.")

    bce_component = torch.stack(bce_losses).mean()
    if pu_losses:
        nnpu_component = torch.stack(pu_losses).mean()
    else:
        nnpu_component = logits.sum() * 0.0

    total = bce_component + float(pu_weight) * nnpu_component
    return total, {
        "bce_active_targets": active_bce,
        "nnpu_active_targets": active_pu,
        "bce_active_count": len(active_bce),
        "nnpu_active_count": len(active_pu),
        "bce_loss": float(bce_component.detach().cpu()),
        "nnpu_loss": float(nnpu_component.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
        "pu_weight": float(pu_weight),
    }

def parameter_count(model: nn.Module) -> Dict[str, int]:
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

def max_abs_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.max(torch.abs(a.detach().cpu() - b.detach().cpu())).item()
    )
