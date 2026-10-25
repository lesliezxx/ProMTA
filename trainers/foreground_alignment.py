"""Segmentation-aware foreground-to-text alignment for MedCLIPSeg."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_foreground_features(patch_features, masks, patch_grid, *, eps=1e-6):
    """Pool patch tokens with the fractional foreground occupancy of each patch.

    Returns one feature per image and a boolean mask identifying images that
    contain foreground.  Keeping this operation separate lets the exact same
    foreground definition drive both the alignment loss and the EMA bank.
    """
    if patch_features.ndim != 3:
        raise ValueError(
            f"patch_features must have shape [B, N, D], got {tuple(patch_features.shape)}"
        )
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)
    if masks.ndim != 4 or masks.shape[1] != 1:
        raise ValueError(
            f"masks must have shape [B, H, W] or [B, 1, H, W], got {tuple(masks.shape)}"
        )
    if masks.shape[0] != patch_features.shape[0]:
        raise ValueError("patch_features and masks must share the same batch size")

    patch_height, patch_width = (int(value) for value in patch_grid)
    if patch_height * patch_width != patch_features.shape[1]:
        raise ValueError(
            "patch_grid does not match the number of visual patch tokens: "
            f"{patch_height}*{patch_width} != {patch_features.shape[1]}"
        )

    # Area interpolation retains the fractional foreground occupancy in a patch.
    patch_masks = F.interpolate(
        masks.to(device=patch_features.device, dtype=torch.float32),
        size=(patch_height, patch_width),
        mode="area",
    ).flatten(1)
    patch_masks = patch_masks.to(dtype=patch_features.dtype).clamp_(0.0, 1.0)
    foreground_mass = patch_masks.sum(dim=1)
    valid = foreground_mass > eps
    foreground_features = (
        patch_features * patch_masks.unsqueeze(-1)
    ).sum(dim=1) / foreground_mass.clamp_min(eps).unsqueeze(-1)
    return foreground_features, valid


def masked_background_features(patch_features, masks, patch_grid, *, eps=1e-6):
    """Pool patch tokens with the complement of foreground occupancy."""
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)
    if masks.ndim != 4 or masks.shape[1] != 1:
        raise ValueError(
            f"masks must have shape [B, H, W] or [B, 1, H, W], got {tuple(masks.shape)}"
        )
    return masked_foreground_features(
        patch_features,
        1.0 - masks.to(dtype=torch.float32).clamp(0.0, 1.0),
        patch_grid,
        eps=eps,
    )


class EMAForegroundPrototypeBank(nn.Module):
    """EMA foreground memories for selected visual layers and final alignment."""

    def __init__(
        self,
        num_layers,
        visual_dim,
        alignment_dim,
        *,
        momentum=0.99,
        gate_init=0.0,
        max_gate=0.15,
    ):
        super().__init__()
        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError("prototype momentum must be in [0, 1)")
        if int(num_layers) < 1:
            raise ValueError("prototype bank requires at least one visual layer")
        self.momentum = float(momentum)
        self.max_gate = float(max_gate)
        self.raw_gates = nn.Parameter(torch.full((int(num_layers),), float(gate_init)))
        self.register_buffer("visual_prototypes", torch.zeros(int(num_layers), int(visual_dim)))
        self.register_buffer("visual_initialized", torch.zeros(int(num_layers), dtype=torch.bool))
        self.register_buffer("alignment_prototype", torch.zeros(int(alignment_dim)))
        self.register_buffer("alignment_initialized", torch.tensor(False, dtype=torch.bool))

    @property
    def gates(self):
        return self.max_gate * torch.tanh(self.raw_gates)

    @torch.no_grad()
    def update_visual(self, layer_slot, foreground_features, valid):
        layer_slot = int(layer_slot)
        if not bool(valid.any()):
            return
        batch_prototype = foreground_features[valid].float().mean(dim=0)
        if bool(self.visual_initialized[layer_slot]):
            self.visual_prototypes[layer_slot].mul_(self.momentum).add_(
                batch_prototype, alpha=1.0 - self.momentum
            )
        else:
            self.visual_prototypes[layer_slot].copy_(batch_prototype)
            self.visual_initialized[layer_slot] = True

    @torch.no_grad()
    def update_alignment(self, foreground_features, valid):
        if not bool(valid.any()):
            return
        batch_prototype = foreground_features[valid].float().mean(dim=0)
        if bool(self.alignment_initialized):
            self.alignment_prototype.mul_(self.momentum).add_(
                batch_prototype, alpha=1.0 - self.momentum
            )
        else:
            self.alignment_prototype.copy_(batch_prototype)
            self.alignment_initialized.fill_(True)

    def inject_visual(self, tokens, layer_slot, *, strength=1.0, eps=1e-6):
        """Inject the stored prototype into patch tokens; preserve the CLS token."""
        layer_slot = int(layer_slot)
        if not bool(self.visual_initialized[layer_slot]) or float(strength) == 0.0:
            return tokens
        prototype = F.normalize(
            self.visual_prototypes[layer_slot].to(device=tokens.device, dtype=tokens.dtype),
            p=2,
            dim=0,
            eps=eps,
        )
        patches = tokens[:, 1:, :]
        relevance = F.cosine_similarity(
            patches, prototype.view(1, 1, -1), dim=-1, eps=eps
        ).unsqueeze(-1)
        gate = self.gates[layer_slot].to(dtype=tokens.dtype) * float(strength)
        injected_patches = patches + gate * relevance * prototype.view(1, 1, -1)
        return torch.cat((tokens[:, :1, :], injected_patches), dim=1)


def foreground_alignment_loss(
    patch_features,
    text_features,
    masks,
    patch_grid,
    *,
    stop_gradient_visual=True,
    eps=1e-6,
    prototype=None,
    prototype_blend=0.0,
    prototype_strength=1.0,
    text_anchor_features=None,
    anchor_weight=0.0,
    rank_weight=0.0,
    rank_margin=0.1,
    background_orth_weight=0.0,
    background_orth_margin=0.0,
):
    """Align pooled foreground patch features with paired text features.

    Args:
        patch_features: Tensor shaped ``[B, N, D]`` without the CLS token.
        text_features: Tensor shaped ``[B, D]``.
        masks: Binary or soft masks shaped ``[B, H, W]`` or ``[B, 1, H, W]``.
        patch_grid: ``(height, width)`` satisfying ``height * width == N``.
        stop_gradient_visual: Detach the visual foreground target, as in TeViA.
        eps: Numerical stability constant.
    """
    if text_features.ndim != 2:
        raise ValueError(
            f"text_features must have shape [B, D], got {tuple(text_features.shape)}"
        )
    if patch_features.shape[0] != text_features.shape[0]:
        raise ValueError("patch_features, text_features, and masks must share the same batch size")
    if patch_features.shape[-1] != text_features.shape[-1]:
        raise ValueError("patch_features and text_features must share the same embedding dimension")

    rank_weight = float(rank_weight)
    background_orth_weight = float(background_orth_weight)
    anchor_weight = torch.as_tensor(
        anchor_weight, device=text_features.device, dtype=text_features.dtype
    )
    if anchor_weight.numel() != 1:
        raise ValueError("anchor_weight must be a scalar")
    anchor_is_negative = bool((anchor_weight.detach() < 0.0).item())
    anchor_is_active = bool((anchor_weight.detach() > 0.0).item())
    if anchor_is_negative or min(rank_weight, background_orth_weight) < 0.0:
        raise ValueError("ORION-inspired FGAlign weights must be non-negative")
    if anchor_is_active:
        if text_anchor_features is None:
            raise ValueError("text_anchor_features are required when anchor_weight > 0")
        if text_anchor_features.shape != text_features.shape:
            raise ValueError("text_anchor_features must match text_features")

    foreground_features, valid = masked_foreground_features(
        patch_features, masks, patch_grid, eps=eps
    )
    if not bool(valid.any()):
        return (patch_features.sum() + text_features.sum()) * 0.0
    if stop_gradient_visual:
        foreground_features = foreground_features.detach()

    foreground_features = F.normalize(foreground_features[valid], p=2, dim=-1, eps=eps)
    blend = float(prototype_blend) * float(prototype_strength)
    if prototype is not None and blend > 0.0:
        if not 0.0 <= blend <= 1.0:
            raise ValueError("effective prototype blend must be between 0 and 1")
        normalized_prototype = F.normalize(
            prototype.to(device=foreground_features.device, dtype=foreground_features.dtype),
            p=2,
            dim=0,
            eps=eps,
        )
        foreground_features = F.normalize(
            (1.0 - blend) * foreground_features
            + blend * normalized_prototype.unsqueeze(0),
            p=2,
            dim=-1,
            eps=eps,
        )
    paired_text_features = F.normalize(text_features[valid], p=2, dim=-1, eps=eps)
    foreground_similarity = (foreground_features * paired_text_features).sum(dim=-1)
    loss = (1.0 - foreground_similarity).mean()

    if anchor_is_active:
        anchors = F.normalize(
            text_anchor_features[valid].detach(), p=2, dim=-1, eps=eps
        )
        anchor_loss = 1.0 - (paired_text_features * anchors).sum(dim=-1)
        loss = loss + anchor_weight * anchor_loss.mean()

    if rank_weight > 0.0 or background_orth_weight > 0.0:
        background_features, background_valid = masked_background_features(
            patch_features, masks, patch_grid, eps=eps
        )
        joint_valid = valid & background_valid
        if bool(joint_valid.any()):
            joint_text = F.normalize(text_features[joint_valid], p=2, dim=-1, eps=eps)
            joint_foreground = F.normalize(
                masked_foreground_features(
                    patch_features, masks, patch_grid, eps=eps
                )[0][joint_valid],
                p=2,
                dim=-1,
                eps=eps,
            )
            joint_background = F.normalize(
                background_features[joint_valid], p=2, dim=-1, eps=eps
            )
            if stop_gradient_visual:
                joint_foreground = joint_foreground.detach()
                joint_background = joint_background.detach()
            foreground_sim = (joint_text * joint_foreground).sum(dim=-1)
            background_sim = (joint_text * joint_background).sum(dim=-1)
            if rank_weight > 0.0:
                ranking_loss = F.relu(
                    float(rank_margin) + background_sim - foreground_sim
                ).mean()
                loss = loss + rank_weight * ranking_loss
            if background_orth_weight > 0.0:
                orth_loss = F.relu(
                    background_sim - float(background_orth_margin)
                ).square().mean()
                loss = loss + background_orth_weight * orth_loss

    return loss
