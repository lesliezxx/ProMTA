"""MAIL-style shared multi-modal affine agents for joint MedCLIPSeg training."""

import copy

import torch
from torch import nn


def mail_strength_at_epoch(mail_cfg, epoch):
    """Return the scheduled MAIL residual strength for one training epoch."""
    if epoch < 0:
        raise ValueError("MAIL schedule epoch must be non-negative")
    if not bool(getattr(mail_cfg, "ENABLED", False)):
        return 0.0
    warmup_epochs = int(getattr(mail_cfg, "WARMUP_EPOCHS", 0))
    ramp_epochs = int(getattr(mail_cfg, "RAMP_EPOCHS", 0))
    if warmup_epochs < 0 or ramp_epochs < 0:
        raise ValueError("MAIL warmup and ramp epochs must be non-negative")
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs <= 1:
        return 1.0
    ramp_epoch = epoch - warmup_epochs
    return min(1.0, max(0.0, float(ramp_epoch) / float(ramp_epochs - 1)))


class MAILAgent(nn.Module):
    """Channel-wise visual/text agents coupled by a low-rank bridge.

    ``bounded=False`` exactly matches the MAIL-only experiment.  The bounded
    path parameterizes a small residual around the identity mapping so the
    constrained joint experiment cannot learn extreme channel rescaling.
    """

    def __init__(
        self,
        visual_dim,
        text_dim,
        rank,
        *,
        bounded=False,
        max_scale_delta=0.15,
        max_bias=0.10,
    ):
        super().__init__()
        if rank < 1:
            raise ValueError("MAIL rank must be positive")
        if max_scale_delta <= 0.0:
            raise ValueError("MAIL max_scale_delta must be positive")
        if max_bias <= 0.0:
            raise ValueError("MAIL max_bias must be positive")

        self.bounded = bool(bounded)
        self.max_scale_delta = float(max_scale_delta)
        self.max_bias = float(max_bias)

        self.visual_a = nn.Parameter(torch.ones(visual_dim))
        self.visual_b = nn.Parameter(torch.zeros(visual_dim))
        self.text_a = nn.Parameter(torch.ones(text_dim))
        self.text_b = nn.Parameter(torch.zeros(text_dim))

        text_scale = text_dim ** -0.5
        visual_scale = visual_dim ** -0.5
        self.text_proj_down = nn.Parameter(text_scale * torch.randn(text_dim, rank))
        self.text_proj_up = nn.Parameter(visual_scale * torch.zeros(rank, visual_dim))

    def effective_parameters(self):
        bridge = self.text_a @ self.text_proj_down @ self.text_proj_up
        if self.bounded:
            visual_scale = 1.0 + self.max_scale_delta * torch.tanh(
                (self.visual_a - 1.0) + bridge
            )
            visual_bias = self.max_bias * torch.tanh(self.visual_b)
            text_scale = 1.0 + self.max_scale_delta * torch.tanh(self.text_a - 1.0)
            text_bias = self.max_bias * torch.tanh(self.text_b)
        else:
            visual_scale = self.visual_a + bridge
            visual_bias = self.visual_b
            text_scale = self.text_a
            text_bias = self.text_b
        return visual_scale, visual_bias, text_scale, text_bias

    def visual_forward(self, visual_tokens):
        visual_scale, visual_bias, _, _ = self.effective_parameters()
        return visual_tokens * visual_scale + visual_bias

    def text_forward(self, text_tokens):
        _, _, text_scale, text_bias = self.effective_parameters()
        return text_tokens * text_scale + text_bias

    def identity_regularization(self):
        visual_scale, visual_bias, text_scale, text_bias = self.effective_parameters()
        return (
            (visual_scale - 1.0).square().mean()
            + visual_bias.square().mean()
            + (text_scale - 1.0).square().mean()
            + text_bias.square().mean()
        )

    def forward(self, visual_tokens, text_tokens, strength=1.0):
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError("MAIL strength must be between 0 and 1")
        visual_out = self.visual_forward(visual_tokens)
        text_out = self.text_forward(text_tokens)
        return (
            visual_tokens + strength * (visual_out - visual_tokens),
            text_tokens + strength * (text_out - text_tokens),
        )


class MAILFusionAgents(nn.Module):
    """Four shared agents aligned with one MedCLIPSeg PVL/encoder stage."""

    INJECTION_POINTS = (
        "pre_pvl",
        "pvl_output",
        "pre_encoder",
        "post_encoder",
    )

    def __init__(self, visual_dim, text_dim, rank, **agent_kwargs):
        super().__init__()
        prototype = MAILAgent(visual_dim, text_dim, rank, **agent_kwargs)
        self.pre_pvl = copy.deepcopy(prototype)
        self.pvl_output = copy.deepcopy(prototype)
        self.pre_encoder = copy.deepcopy(prototype)
        self.post_encoder = copy.deepcopy(prototype)

    def identity_regularization(self, enabled_points=None):
        points = self.INJECTION_POINTS if enabled_points is None else tuple(enabled_points)
        unknown = set(points) - set(self.INJECTION_POINTS)
        if unknown:
            raise ValueError(f"Unknown MAIL injection points: {sorted(unknown)}")
        if not points:
            raise ValueError("At least one MAIL injection point must be enabled")
        return torch.stack([
            getattr(self, point).identity_regularization()
            for point in points
        ]).mean()
