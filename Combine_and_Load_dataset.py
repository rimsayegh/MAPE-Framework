#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RL–XAI-CHEST (Logit-Margin Version)

Trains a CHEST-style noise model using logit-margin preservation.
Oversamples low-margin (boundary) states to improve learning signal.
"""

import os
import numpy as np
import torch
import torch.optim as optim
import torch.utils.data as data
from torch.utils.data import WeightedRandomSampler
from tqdm.auto import tqdm
import matplotlib.pyplot as plt



MODEL_PATH = "/home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/best_model_ppo_simu5g.zip"

DATASET_PATH_1 = "/home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/Test_180UEs_1/holdout_dataset_180UES.pkl"
DATASET_PATH_2 = "/home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/Test_120UEs_20episodes/holdout_dataset.pkl"
DATASET_PATH_3 = "/home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/Test_180UEs_diffCPU2/holdout_dataset.pkl"



os.makedirs(SAVE_DIR, exist_ok=True)

# Dataset loading & combination

class CombinedObsMaskDataset(data.Dataset):
    def __init__(self, obs, mask):
        self.obs = obs
        self.mask = mask

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return self.obs[idx], self.mask[idx]


print("Loading datasets...")
dataset_1 = ObsMaskDataset(DATASET_PATH_1)
dataset_2 = ObsMaskDataset(DATASET_PATH_2)
dataset_3 = ObsMaskDataset(DATASET_PATH_3)


assert dataset_1.obs.shape[1] == dataset_2.obs.shape[1]
assert dataset_1.obs.shape[1] == dataset_3.obs.shape[1]

assert dataset_1.mask.shape[1] == dataset_2.mask.shape[1]
assert dataset_1.mask.shape[1] == dataset_3.mask.shape[1]

obs_all = torch.cat([dataset_1.obs, dataset_2.obs, dataset_3.obs], dim=0)
mask_all = torch.cat([dataset_1.mask, dataset_2.mask, dataset_3.mask], dim=0)

combined_dataset = CombinedObsMaskDataset(obs_all, mask_all)


N, obs_dim = obs_all.shape
action_dim = mask_all.shape[1]

print(f"Combined dataset size: {N}")
print(f"Observation dimension: {obs_dim}")
print(f"Action dimension: {action_dim}")

val_size = int(VAL_SPLIT * N)
train_size = N - val_size

train_dataset, val_dataset = data.random_split(
    combined_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)


