import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

import utils


def _crop_patches(img, patch=33, stride=14):
    h, w = img.shape
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            yield img[y:y + patch, x:x + patch]


def _down_up(y_patch, scale):
    t = torch.from_numpy(y_patch).float()[None, None]
    small = F.interpolate(t, scale_factor=1.0 / scale, mode="bicubic", antialias=True)
    return F.interpolate(small, size=y_patch.shape, mode="bicubic").squeeze().numpy()


def build_train_patches(train_dir, scale, patch=33, stride=14, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return d["inputs"], d["labels"]

    inputs, labels = [], []
    files = sorted(f for f in os.listdir(train_dir) if f.lower().endswith((".png", ".jpg", ".bmp")))
    for name in files:
        rgb = np.asarray(Image.open(os.path.join(train_dir, name)).convert("RGB"), dtype=np.float64)
        y = utils.rgb_to_y(rgb)
        for p in _crop_patches(y, patch, stride):
            inputs.append(utils.norm_y(_down_up(p, scale)))
            labels.append(utils.norm_y(p))
    inputs = np.stack(inputs)[:, None].astype(np.float32)
    labels = np.stack(labels)[:, None].astype(np.float32)
    if cache:
        np.savez_compressed(cache, inputs=inputs, labels=labels)
    return inputs, labels


def augment_batch(x, y):
    """Same random flip/rotation applied to a whole batch (done on GPU)."""
    k = torch.randint(0, 4, (1,)).item()
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
        y = torch.rot90(y, k, dims=(-2, -1))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(-1,))
        y = torch.flip(y, dims=(-1,))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(-2,))
        y = torch.flip(y, dims=(-2,))
    return x, y


class TrainDataset(Dataset):
    def __init__(self, inputs, labels):
        self.inputs = torch.from_numpy(inputs)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        return self.inputs[i], self.labels[i]


def load_bench_pair(hr_path, lr_path, scale):
    """Return Y(HR) and bicubic-upscaled Y(LR) at HR resolution."""
    hr_rgb = utils.load_rgb(hr_path)
    lr_rgb = utils.load_rgb(lr_path)
    y_hr = utils.rgb_to_y(hr_rgb)
    y_lr = utils.rgb_to_y(lr_rgb)
    t = torch.from_numpy(y_lr).float()[None, None]
    y_up = F.interpolate(t, size=y_hr.shape, mode="bicubic", align_corners=False).squeeze().numpy()
    return y_hr, y_up
