import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def split_data(data, mode, seed=1):
    """Shuffle the shapes and return the first 70% for training or the last 20% for testing.

    The remaining 10% are not used. The same seed always gives the same split.
    """
    if mode not in ["train", "test"]:
        raise ValueError("Mode must be train or test!")
    data = list(data)
    random.Random(seed).shuffle(data)
    return data[:int(0.7 * len(data))] if mode == "train" else data[int(0.8 * len(data)):]


class ThreeDAPDataset(Dataset):
    """One item is one object, together with all its affordances and all their poses."""
    def __init__(self, data_path, mode, seed=1):
        """
        Args:
            data_path (str): path to the dataset
            mode (str): "train" or "test"
            seed (int): seed of the train/test split
        """
        super().__init__()
        with open(data_path, "rb") as f:
            self.shapes = split_data(pickle.load(f), mode, seed)
        self.point_clouds = np.stack([shape["full_shape"]["coordinate"] for shape in self.shapes]).astype(np.float32)
        self.fps_cache = None   # precomputed farthest point sampling, see `precompute_fps`

    def __getitem__(self, index):
        shape = self.shapes[index]
        affordances = shape["affordance"]
        item = dict(
            xyz=torch.from_numpy(self.point_clouds[index]),
            text=list(affordances),
            affordance_label=torch.from_numpy(np.stack([shape["full_shape"]["label"][a].squeeze(-1) for a in affordances])).long(),
            poses=torch.from_numpy(np.stack([shape["pose"][a] for a in affordances])).float(),
        )
        if self.fps_cache is not None:  # choose one of the samplings at random
            variant = torch.randint(self.fps_cache[0].shape[1], (1,)).item()
            item["fps_idx"] = [idx[index, variant] for idx in self.fps_cache]
        return item

    def __len__(self):
        return len(self.shapes)

    @staticmethod
    def collate_fn(items):
        """Combine B objects into a batch.

        Objects have different numbers of affordances, so the P object-affordance pairs of the batch
        are concatenated, and `object_index` tells which object each pair belongs to.
        """
        batch = dict(
            xyz=torch.stack([item["xyz"] for item in items]),       # [B, 2048, 3]
            object_index=torch.cat([torch.full((len(item["text"]),), i) for i, item in enumerate(items)]),  # [P]
            text=[text for item in items for text in item["text"]],     # P strings
            affordance_label=torch.cat([item["affordance_label"] for item in items]),   # [P, 2048]
            poses=torch.cat([item["poses"] for item in items]),     # [P, 50, 4, 4]
        )
        if "fps_idx" in items[0]:
            batch["fps_idx"] = [torch.stack(idx) for idx in zip(*[item["fps_idx"] for item in items])]
        return batch
