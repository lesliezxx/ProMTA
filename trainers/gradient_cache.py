"""Low-memory exact feature-gradient decomposition for MedCLIPSeg SoftCon."""

import torch
import torch.nn.functional as F


def cached_soft_contrastive_loss(
    current_patch_mean,
    current_text_features,
    cached_patch_means,
    cached_text_features,
    start,
    temperature,
):
    """Return the full-batch SoftCon loss with one differentiable micro-batch.

    Summing gradients from one call per disjoint micro-batch is exactly the
    gradient of the original full-batch loss with respect to all features.
    Cached tensors must be detached and numerically match their recomputation.
    """
    end = start + current_patch_mean.shape[0]
    patch_all = torch.cat(
        (cached_patch_means[:start], current_patch_mean, cached_patch_means[end:]),
        dim=0,
    )
    text_all = torch.cat(
        (cached_text_features[:start], current_text_features, cached_text_features[end:]),
        dim=0,
    )
    logits_per_image = (patch_all @ text_all.T) / temperature
    logits_per_text = (text_all @ patch_all.T) / temperature
    with torch.no_grad():
        text_sim = (cached_text_features @ cached_text_features.T) / temperature
        text_sim = text_sim / text_sim.norm(dim=-1, keepdim=True)
        soft_targets = F.softmax(text_sim, dim=-1)
    loss_i2t = -(soft_targets * F.log_softmax(logits_per_image, dim=-1)).sum(dim=-1).mean()
    loss_t2i = -(soft_targets.T * F.log_softmax(logits_per_text, dim=-1)).sum(dim=-1).mean()
    return (loss_i2t + loss_t2i) / 2
