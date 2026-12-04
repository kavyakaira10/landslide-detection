import torch
import torch.nn.functional as F


def segmentation_loss(logits, target, variant):
    logits = logits.float()
    if variant == "bce":
        return F.binary_cross_entropy_with_logits(logits, target)
    if variant == "bce_dice":
        probability = logits.sigmoid()
        intersection = (probability * target).sum()
        dice = (2 * intersection + 1e-6) / (probability.sum() + target.sum() + 1e-6)
        return 0.5 * (F.binary_cross_entropy_with_logits(logits, target) + 1 - dice)
    if variant == "focal":
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        alpha = torch.where(target == 1, 0.25, 0.75)
        return (alpha * (-torch.expm1(-bce)).square() * bce).mean()
    raise ValueError(f"Unknown loss: {variant}")
