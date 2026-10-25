"""Anchor-weight schedules and bounded trainable correction for FGAlign."""

import math

import torch
from torch import nn


VALID_SCHEDULES = frozenset({"fixed", "ratio_fixed", "ratio_cosine"})


def ratio_anchor_target(data_percentage):
    """Return clip(0.05 / r, 0.05, 0.5), where r is the data fraction."""
    percentage = float(data_percentage)
    if not 0.0 < percentage <= 100.0:
        raise ValueError("data_percentage must be in (0, 100]")
    fraction = percentage / 100.0
    return min(0.5, max(0.05, 0.05 / fraction))


def anchor_weight_at_epoch(
    schedule,
    data_percentage,
    epoch,
    num_epochs,
    *,
    fixed_weight=0.5,
    schedule_start_epoch=10,
):
    """Compute the non-learnable base anchor weight for a zero-based epoch."""
    schedule = str(schedule).lower()
    if schedule not in VALID_SCHEDULES:
        raise ValueError(
            f"Unknown anchor schedule {schedule!r}; expected one of {sorted(VALID_SCHEDULES)}"
        )
    fixed_weight = float(fixed_weight)
    if fixed_weight < 0.0:
        raise ValueError("fixed_weight must be non-negative")
    if schedule == "fixed":
        return fixed_weight

    target = ratio_anchor_target(data_percentage)
    if schedule == "ratio_fixed":
        return target

    epoch = int(epoch)
    num_epochs = int(num_epochs)
    schedule_start_epoch = int(schedule_start_epoch)
    if num_epochs < 1:
        raise ValueError("num_epochs must be positive")
    if not 0 <= epoch < num_epochs:
        raise ValueError("epoch must be zero-based and smaller than num_epochs")
    if schedule_start_epoch < 0:
        raise ValueError("schedule_start_epoch must be non-negative")

    current_epoch = epoch + 1
    if current_epoch <= schedule_start_epoch or num_epochs <= schedule_start_epoch:
        return fixed_weight
    progress = (current_epoch - schedule_start_epoch) / (
        num_epochs - schedule_start_epoch
    )
    progress = min(1.0, max(0.0, progress))
    return target + 0.5 * (fixed_weight - target) * (
        1.0 + math.cos(math.pi * progress)
    )


class BoundedAnchorWeight(nn.Module):
    """Apply a bounded learnable multiplier around a scheduled base weight."""

    def __init__(
        self,
        initial_weight=0.0,
        *,
        learnable=False,
        max_relative_delta=0.5,
        regularization_weight=0.0,
    ):
        super().__init__()
        initial_weight = float(initial_weight)
        max_relative_delta = float(max_relative_delta)
        regularization_weight = float(regularization_weight)
        if initial_weight < 0.0:
            raise ValueError("initial_weight must be non-negative")
        if not 0.0 <= max_relative_delta < 1.0:
            raise ValueError("max_relative_delta must be in [0, 1)")
        if regularization_weight < 0.0:
            raise ValueError("regularization_weight must be non-negative")
        self.learnable = bool(learnable)
        self.max_relative_delta = max_relative_delta
        self.regularization_weight = regularization_weight
        # The scheduled base is runtime state rather than learned model state.
        # Keeping it non-persistent preserves strict loading of checkpoints
        # created before anchor scheduling was introduced.
        self.register_buffer(
            "base_weight", torch.tensor(initial_weight), persistent=False
        )
        if self.learnable:
            self.adjustment = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("adjustment", None)

    def set_base_weight(self, weight):
        weight = float(weight)
        if weight < 0.0:
            raise ValueError("anchor base weight must be non-negative")
        self.base_weight.fill_(weight)

    def forward(self):
        if self.adjustment is None:
            return self.base_weight
        multiplier = 1.0 + self.max_relative_delta * torch.tanh(self.adjustment)
        return self.base_weight * multiplier

    def regularization(self):
        if self.adjustment is None:
            return self.base_weight.sum() * 0.0
        return self.regularization_weight * self.adjustment.square()
