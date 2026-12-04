"""Controlled training and validation helpers."""
import time

import numpy as np
import torch

from .losses import segmentation_loss


def train_epoch(model, loader, optimizer, scaler, variant, limit=None):
    model.train()
    loss_sum = 0.0
    samples = 0
    for step, (image, target) in enumerate(loader, 1):
        image, target = image.cuda(non_blocking=True), target.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            logits = model(image)
        loss = segmentation_loss(logits, target, variant)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach().item() * len(image)
        samples += len(image)
        if step == limit:
            break
    return loss_sum / samples


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    probabilities, masks = [], []
    for image, mask in loader:
        with torch.autocast("cuda"):
            logits = model(image.cuda(non_blocking=True))
        probabilities.append(logits.float().sigmoid().cpu().numpy()[:, 0])
        masks.append(mask.numpy()[:, 0].astype(bool))
    return np.concatenate(probabilities), np.concatenate(masks)


@torch.inference_mode()
def inference_latency(model):
    model.eval()
    tile = torch.zeros((1, 14, 128, 128), device="cuda")
    with torch.autocast("cuda"):
        for _ in range(20):
            model(tile)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            model(tile)
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 10
