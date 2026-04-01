#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pickle
import numpy as np
import torch
import torch.utils.data as data
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from S5Py_Agent.XRL_PPO.X_MPPO import XMaskablePPO
from sb3_contrib import MaskablePPO
from S5Py_Agent.XRL_PPO.morl_policy_XRL import AuxMultiHeadMaskablePolicy
from noise_model_architecture import NoiseModel
from Dataset_wrapper import ObsMaskDataset
from train_noise_model_logit_Margin import CombinedObsMaskDataset

# =========================
# Paths
# =========================
#MODEL_PATH = "/home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/best_model_ppo_simu5g.zip"
MODEL_PATH = "/home/hela-marouane/Documents/ppo_simu5g/MPPO-5MECs/optuna_trial_0/best_model_ppo_simu5g.zip"
NOISE_MODEL_PATH = "/home/hela-marouane/Documents/ppo_simu5g/MPPO-5MECs/xai_chest_combined_5MECs_FNN25/noise_model_logit_margin_xaichest_combined.pth"
#DATASET_PATH = "//home/hela-marouane/Documents/ppo_simu5g/XRL_MPPO/optuna_trial_4/Test_180UEs_1/holdout_dataset.pkl"
DATASET_PATH = "/home/hela-marouane/Documents/ppo_simu5g/MPPO-5MECs/optuna_trial_0/holdout_dataset.pkl"
SAVE_DIR = "/home/hela-marouane/Documents/ppo_simu5g/MPPO-5MECs/xai_chest_combined_5MECs_FNN25"

os.makedirs(SAVE_DIR, exist_ok=True)

EPSILON = 0.1
BATCH_SIZE = 256
device = "cuda" if torch.cuda.is_available() else "cpu"



# Utilities
def compute_logit_margin(logits):
    top2 = torch.topk(logits, k=2, dim=1).values
    return top2[:, 0] - top2[:, 1]



# Load dataset
#dataset = ObsMaskDataset(DATASET_PATH)
#Test 
with open(DATASET_PATH, "rb") as f:
            try:
                raw = torch.load(f, map_location="cpu")
            except Exception:
                f.seek(0)
                raw = pickle.load(f)
                print(len(raw))


        # Keep only what XAI needs.
obs_list, mask_list = [], []
for s in raw:
    if "obs" not in s:
        raise KeyError("Each sample must include 'obs' and 'mask'.")
    obs_list.append(np.asarray(s["obs"], dtype=np.float32))
    

obs_all  = torch.tensor(np.stack(obs_list), dtype=torch.float32)

dataset = CombinedObsMaskDataset(obs_all)
# sanity: shapes
assert obs_all.ndim == 2, f"obs tensor must be 2D, got {obs_all.shape}"

#Test

loader = data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

N, obs_dim = dataset.obs.shape
#action_dim = dataset.mask.shape[1]
action_dim = 3

print(f"Dataset size: {N}")
print(f"Obs dim: {obs_dim}, Action dim: {action_dim}")


# Load policy
model = MaskablePPO.load(
    MODEL_PATH,
    device="cpu"
   # custom_objects={"policy_class": AuxMultiHeadMaskablePolicy},
)
policy = model.policy.to(device)
policy.eval()



# Load noise model
noise_model = NoiseModel(
    obs_dim=obs_dim,
    h1=25,
    h2=25,
    h3=25
).to(device)

ckpt = torch.load(NOISE_MODEL_PATH, map_location=device)
noise_model.load_state_dict(ckpt["noise_model_state_dict"])
noise_model.eval()



# Collect B_i
B_all = []
B_boundary = []

with torch.no_grad():
    #for obs, mask in tqdm(loader):
    for obs in tqdm(loader):
        obs = obs.to(device)

        # Policy margin
        logits = policy.get_distribution(obs).distribution.logits
        margins = compute_logit_margin(logits)

        # Noise model
        _, B = noise_model(obs)  # [B, obs_dim]

        B_all.append(B.cpu())

        boundary_idx = margins < EPSILON
        if boundary_idx.any():
            B_boundary.append(B[boundary_idx].cpu())

B_all = torch.cat(B_all, dim=0)

if len(B_boundary) == 0:
    B_boundary = B_all
    #raise RuntimeError("No boundary states found — increase EPSILON.")

#B_boundary = torch.cat(B_boundary, dim=0)

print(f"Boundary states: {B_boundary.shape[0]} ({100*B_boundary.shape[0]/N:.2f}%)")



# Compute statistics
mean_all = B_all.mean(dim=0).numpy()
std_all = B_all.std(dim=0).numpy()

mean_boundary = B_boundary.mean(dim=0).numpy()
std_boundary = B_boundary.std(dim=0).numpy()



# Plot
x = np.arange(obs_dim)
width = 0.4

plt.figure(figsize=(16, 5))

plt.bar(x - width/2, mean_all, width,
        yerr=std_all, capsize=3, label="All states", alpha=0.7)

#plt.bar(x + width/2, mean_boundary, width,
 #       yerr=std_boundary, capsize=3, label="Boundary-only states", alpha=0.9)

plt.xlabel("Feature index")
plt.ylabel("Bᵢ (noise tolerance)")
#plt.title("CHEST per-feature noise tolerance\nAll states vs Boundary-only states")
plt.title("CHEST per-feature noise tolerance")
plt.legend()
plt.tight_layout()

out_path = os.path.join(SAVE_DIR, "Bi_all_vs_boundary.png")
plt.savefig(out_path, dpi=150)
plt.show()

print(f"Saved plot to: {out_path}")


# Convert to numpy if needed
B_all = np.asarray(B_all)
B_boundary = np.asarray(B_boundary)

mean_all = B_all.mean(axis=0)
std_all = B_all.std(axis=0)

mean_boundary = B_boundary.mean(axis=0)
std_boundary = B_boundary.std(axis=0)

np.savez(
    os.path.join(SAVE_DIR, "bi_stats_all_vs_boundary.npz"),
    mean_all=mean_all,
    std_all=std_all,
    mean_boundary=mean_boundary,
    std_boundary=std_boundary,
)

print("✓ Saved bi_stats_all_vs_boundary.npz")
print("  mean_all shape:", mean_all.shape)
print("  mean_boundary shape:", mean_boundary.shape)