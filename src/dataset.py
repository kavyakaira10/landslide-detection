"""Manifest-backed HDF5 dataset and Windows-safe loaders."""
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing import Preprocessor


def augment(image, mask):
    for axis in (-1, -2):
        if torch.rand(()).item() < 0.5:
            image, mask = np.flip(image, axis), np.flip(mask, axis)
    turns = int(torch.randint(4, ()).item())
    return np.rot90(image, turns, (-2, -1)), np.rot90(mask, turns, (-2, -1))


class LandslideDataset(Dataset):
    def __init__(self, root, split, channels=14, augmentation=True):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        root = Path(root)
        self.ids = tuple((root / f"configs/splits/{split}.txt").read_text().split())
        self.data = root / "data/TrainData"
        self.preprocess = Preprocessor(root / "configs/normalization_stats.json", channels)
        self.augmentation = augmentation and split == "train"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample = self.ids[index]
        image_path = self.data / f"img/image_{sample}.h5"
        mask_path = self.data / f"mask/mask_{sample}.h5"
        try:
            with h5py.File(image_path, "r") as file:
                image = self.preprocess(file["img"][:])
            with h5py.File(mask_path, "r") as file:
                mask = file["mask"][:]
            if mask.shape != (128, 128) or not np.all((mask == 0) | (mask == 1)):
                raise ValueError("Expected a binary 128×128 mask")
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"Sample {sample}: {image_path}, {mask_path}: {error}") from error
        mask = mask[None, ...].astype(np.float32)
        if self.augmentation:
            image, mask = augment(image, mask)
        return torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(np.ascontiguousarray(mask))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(root, split, batch=8, workers=0, seed=42):
    return DataLoader(
        LandslideDataset(root, split), batch_size=batch, shuffle=split == "train",
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
