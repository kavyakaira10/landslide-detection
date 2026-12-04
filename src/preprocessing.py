"""Index-aligned preprocessing for Landslide4Sense HDF5 tiles."""
import json
from pathlib import Path

import numpy as np

CHANNELS = tuple(f"B{i:02d}" for i in range(1, 13)) + ("Slope", "DEM")
IMAGE_SHAPE = (128, 128, 14)


class Preprocessor:
    def __init__(self, stats_path, channels=14):
        stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
        if channels not in (12, 14):
            raise ValueError("Expected 12 or 14 input channels")
        if stats["fit_split"] != "train" or tuple(stats["channel_order"]) != CHANNELS:
            raise ValueError("Expected training statistics in Landslide4Sense channel order")
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["safe_std"], dtype=np.float32)
        if mean.shape != (14,) or std.shape != (14,):
            raise ValueError("Expected 14 means and safe standard deviations")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 1e-6):
            raise ValueError("Invalid normalization statistics")
        self.mean = mean[:channels]
        self.std = std[:channels]

    def __call__(self, image):
        if image.shape != IMAGE_SHAPE or not np.isfinite(image).all():
            raise ValueError("Expected a finite HWC 128×128×14 image")
        selected = image[..., :len(self.mean)].astype(np.float32)
        return np.ascontiguousarray(((selected - self.mean) / self.std).transpose(2, 0, 1))
