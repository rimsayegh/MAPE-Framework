import os
import io
import zipfile
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

class ObsMaskDataset(Dataset):
    def __init__(self, pkl_path: str):
        #with open(pkl_path, "rb") as f:
         #   raw = pickle.load(f)
      
        with open(pkl_path, "rb") as f:
            try:
                raw = torch.load(f, map_location="cpu")
            except Exception:
                f.seek(0)
                raw = pickle.load(f)
                print(len(raw))


        # Keep only what XAI needs.
        obs_list, mask_list = [], []
        for s in raw:
            if "obs" not in s or "mask" not in s:
                raise KeyError("Each sample must include 'obs' and 'mask'.")
            obs_list.append(np.asarray(s["obs"], dtype=np.float32))
            mask_list.append(np.asarray(s["mask"], dtype=np.int8))

        self.obs  = torch.tensor(np.stack(obs_list), dtype=torch.float32)
        self.mask = torch.tensor(np.stack(mask_list), dtype=torch.int8)

        # sanity: shapes
        assert self.obs.ndim == 2, f"obs tensor must be 2D, got {self.obs.shape}"
        assert self.mask.ndim == 2, f"mask tensor must be 2D, got {self.mask.shape}"
        assert self.obs.shape[0] == self.mask.shape[0], "obs/mask N mismatch"

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return self.obs[idx], self.mask[idx]
