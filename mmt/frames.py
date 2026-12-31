"""Transform ordered, extracted face crops into interleaved RGB clips."""

import json
import numpy as np
import torch
from PIL import Image
from .splits import HOME


class ClipReader:
    def __init__(self):
        cfg = json.loads((HOME / "configs" / "evaluation.json").read_text())
        self.side = cfg["image_size"]
        self.indices = (
            torch.tensor(cfg["offsets"])[:, None]
            + torch.arange(cfg["length"]) * cfg["stride"]
        )
        if sorted(self.indices.flatten().tolist()) != list(range(32)):
            raise ValueError("The four views must cover all 32 positions once")
        self.mean = torch.tensor(cfg["mean"])[:, None, None]
        self.std = torch.tensor(cfg["std"])[:, None, None]

    def read(self, folder):
        paths = sorted(folder.glob("frame_*.jpg"))
        if len(paths) != 32:
            raise ValueError(f"Expected 32 face crops in {folder}, got {len(paths)}")
        data = np.empty((len(paths), self.side, self.side, 3), dtype=np.uint8)
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                data[index] = image.convert("RGB").resize(
                    (self.side, self.side), Image.Resampling.BILINEAR
                )
        frames = torch.from_numpy(data).permute(0, 3, 1, 2).float().div_(255)
        return frames.sub_(self.mean).div_(self.std)[self.indices].contiguous()
