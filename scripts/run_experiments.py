"""Run from the repository root with python -m scripts.run_experiments."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from src.dataset import LandslideDataset, make_loader, seed_everything
from src.losses import segmentation_loss
from src.metrics import evaluate, select_threshold
from src.models.unet import UNet
from src.training import inference_latency, predict, train_epoch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
SEED = 42
BATCH = 8
LR = 0.001
THRESHOLDS = [i / 100 for i in range(5, 96, 5)]
VARIANTS = ("bce", "bce_dice", "focal")


def write_json(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def setup():
    seed_everything(SEED)
    model = UNet().cuda()
    return model, torch.optim.Adam(model.parameters(), lr=LR), torch.amp.GradScaler("cuda")


def sanity():
    data = LandslideDataset(ROOT, "train", augmentation=False)
    positive = []
    for i in range(len(data)):
        image, mask = data[i]
        if mask.sum() >= 128:
            positive.append((image, mask))
        if len(positive) == 4:
            break
    image, target = (torch.stack(items).cuda() for items in zip(*positive))
    model, optimizer, scaler = setup()
    passes = []
    for step in range(1, 401):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            logits = model(image)
        loss = segmentation_loss(logits, target, "bce")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 25 == 0:
            f1 = evaluate(logits.detach().float().sigmoid().cpu().numpy()[:, 0],
                          target.cpu().numpy()[:, 0], 0.5, regions=False)["f1"]
            passes.append({"step": step, "loss": loss.item(), "f1": f1})
            if loss.item() < 0.03 and f1 is not None and f1 >= 0.97:
                break
    write_json(RESULTS / "sanity.json", passes)
    print("Overfit sanity", passes[-1], flush=True)
    if passes[-1]["loss"] >= 0.03 or (passes[-1]["f1"] or 0) < 0.97:
        raise RuntimeError("Overfit sanity check failed")


def benchmark():
    rows = []
    for workers in (0, 2):
        model, optimizer, scaler = setup()
        loader = make_loader(ROOT, "train", BATCH, workers, SEED)
        train_epoch(model, loader, optimizer, scaler, "bce", limit=10)
        start = time.perf_counter()
        train_epoch(model, loader, optimizer, scaler, "bce", limit=100)
        seconds = (time.perf_counter() - start) / 100
        del loader
        loader = make_loader(ROOT, "val", BATCH, workers, SEED)
        start = time.perf_counter()
        probability, target = predict(model, loader)
        evaluate(probability, target, 0.5, regions=False)
        validation = time.perf_counter() - start
        rows.append({"workers": workers, "step_seconds": seconds, "validation_seconds": validation,
                     "epoch_seconds": math.ceil(2659 / BATCH) * seconds + validation})
        del loader
    write_json(RESULTS / "benchmark.json", rows)
    return min(rows, key=lambda row: row["epoch_seconds"])


def train(variant, settings):
    seed_everything(SEED)
    train_loader = make_loader(ROOT, "train", BATCH, settings["workers"], SEED)
    val_loader = make_loader(ROOT, "val", BATCH, settings["workers"], SEED)
    model, optimizer, scaler = setup()
    archive = CHECKPOINTS / f"{variant}.pth"
    if archive.exists():
        raise RuntimeError(f"Existing checkpoint for {variant}. Preserve its weights and logs before starting a fresh run.")
    history = []
    best, best_epoch = -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        loss = train_epoch(model, train_loader, optimizer, scaler, variant)
        probabilities, masks = predict(model, val_loader)
        metrics = evaluate(probabilities, masks, 0.5, regions=False)
        history.append({"epoch": epoch, "train_loss": loss, "lr": LR, **metrics})
        f1 = metrics["f1"] or 0
        if f1 > best:
            best, best_epoch = f1, epoch
            atomic_checkpoint(model.state_dict(), archive)
        write_csv(RESULTS / f"{variant}_epochs.csv", history)
        print(variant, epoch, f"loss={loss:.4f} val_f1={f1:.4f}", flush=True)
    seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(archive, weights_only=True))
    probabilities, masks = predict(model, val_loader)
    sweep = [{"threshold": threshold, **evaluate(probabilities, masks, threshold, regions=False)}
             for threshold in THRESHOLDS]
    selected = select_threshold(sweep)["threshold"]
    for row in sweep:
        if row["threshold"] in (0.5, selected):
            row.update(evaluate(probabilities, masks, row["threshold"]))
    write_csv(RESULTS / f"{variant}_validation.csv", sweep)
    write_json(RESULTS / f"{variant}_run.json", {
        **settings, "variant": variant, "best_epoch": best_epoch, "threshold": selected,
        "training_seconds": seconds, "inference_ms": inference_latency(model),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_sha256": digest(archive),
    })

def atomic_checkpoint(state, path):
    scratch = path.with_suffix(".tmp")
    torch.save(state, scratch)
    scratch.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("mandatory", "focal"))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    settings_file = RESULTS / "training_protocol.json"
    if (RESULTS / "freeze.json").exists():
        raise RuntimeError("Held-out protocol is frozen")
    if settings_file.exists():
        settings = json.loads(settings_file.read_text())
    elif args.stage == "mandatory":
        sanity()
        timing = benchmark()
        epochs = min(30, int(4 * 3600 / (2 * 1.25 * timing["epoch_seconds"])))
        if epochs < 1:
            raise RuntimeError("Mandatory training does not fit the allocation")
        settings = {"epochs": epochs, "workers": timing["workers"], "batch_size": BATCH,
                    "seed": SEED, "lr": LR, "optimizer": "Adam", "amp": "float16",
                    "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(), "control": "shared architecture and initial state",
                    "losses": {"bce": "unweighted", "bce_dice": "0.5 BCE + 0.5 soft Dice, eps 1e-6",
                               "focal": "foreground alpha 0.25, gamma 2"},
                    "data_sha256": {str(path.relative_to(ROOT)): digest(path)
                        for path in sorted((ROOT / "configs").rglob("*.txt"))
                        + [ROOT / "configs/normalization_stats.json"]}}
        write_json(settings_file, settings)
        print("Benchmark and budget", timing, settings, flush=True)
    else:
        parser.error("Run mandatory experiments first")
    for name, expected in settings["data_sha256"].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Training input manifest or statistics changed: {name}")
    if args.stage == "focal" and not all((RESULTS / f"{v}_run.json").exists() for v in VARIANTS[:2]):
        parser.error("Both mandatory experiments must be complete before Focal")
    for variant in (VARIANTS[:2] if args.stage == "mandatory" else VARIANTS[2:]):
        if not (RESULTS / f"{variant}_run.json").exists():
            train(variant, settings)


if __name__ == "__main__":
    main()
