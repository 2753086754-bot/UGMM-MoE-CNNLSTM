"""
Module 4: PyTorch数据集与DataLoader (修复版)
========================================
★ 修复清单:
  1. 【修复3.2】智能数据增强: 方向性地形特征(Aspect, Eastness, Northness等)
     不参与翻转/旋转, 只增强各向同性特征(光谱、曲率、DEM等)
  2. 增加 directional_channels 参数, 由 FeatureConfig 传入
  3. 保持其余逻辑不变
========================================
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from typing import Optional, Dict, List, Tuple
import pickle
import os


class SOCDataset(Dataset):
    """
    SOC预测PyTorch数据集 (修复版)

    返回dict:
        'spatial':       [31, 5, 5]  tensor
        'climate':       [12, 2]     tensor
        'target_soc20':  [1]         tensor
        'target_soc100': [1]         tensor
        'has_deep':      bool
        'region':        int
        'year':          str
    """

    def __init__(self,
                 spatial: np.ndarray,
                 climate: np.ndarray,
                 soc_20: np.ndarray,
                 soc_100: np.ndarray,
                 has_deep: np.ndarray,
                 region: Optional[np.ndarray] = None,
                 year: Optional[np.ndarray] = None,
                 spatial_scaler: Optional[object] = None,
                 climate_scaler: Optional[object] = None,
                 fit_scalers: bool = False,
                 is_train: bool = False,
                 directional_channels: Optional[List[int]] = None):
        """
        参数:
            directional_channels: 方向性特征的通道索引列表
                                  这些通道不参与翻转/旋转增强
        """
        self.N = spatial.shape[0]
        self.is_train = is_train
        self.directional_channels = directional_channels or []

        # ---- 标准化空间特征 ----
        C = spatial.shape[1]
        spatial_flat = spatial.reshape(self.N, C, -1)

        if fit_scalers or spatial_scaler is None:
            self.spatial_scaler = ChannelWiseScaler(C)
            self.spatial_scaler.fit(spatial_flat)
        else:
            self.spatial_scaler = spatial_scaler

        spatial_normed = self.spatial_scaler.transform(spatial_flat)
        self.spatial = spatial_normed.reshape(spatial.shape)

        # ---- 标准化气候特征 ----
        climate_flat = climate.reshape(self.N, -1)

        if fit_scalers or climate_scaler is None:
            self.climate_scaler = StandardScaler()
            self.climate_scaler.fit(climate_flat)
        else:
            self.climate_scaler = climate_scaler

        climate_normed = self.climate_scaler.transform(climate_flat)
        self.climate = climate_normed.reshape(climate.shape)

        # ---- 目标值 ----
        self.soc_20 = soc_20.astype(np.float32)
        self.soc_100 = np.nan_to_num(soc_100, nan=0.0).astype(np.float32)
        self.has_deep = has_deep.astype(bool)

        # ---- 元信息 ----
        self.region = region if region is not None else np.zeros(self.N, dtype=np.int32)
        self.year = year if year is not None else np.zeros(self.N, dtype=np.int32)

        # ★ 预计算: 各向同性通道的mask (用于选择性增强)
        all_channels = set(range(spatial.shape[1]))
        dir_channels = set(self.directional_channels)
        self.isotropic_channels = sorted(all_channels - dir_channels)

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        year_val = self.year[idx]
        try:
            year_out = int(year_val)
        except (ValueError, TypeError):
            year_out = str(year_val)

        spatial_data = self.spatial[idx].copy()

        if self.is_train:
            spatial_data = self._smart_augment(spatial_data)

        spatial_tensor = torch.FloatTensor(spatial_data.copy())

        return {
            "spatial": spatial_tensor,
            "climate": torch.FloatTensor(self.climate[idx]),
            "target_soc20": torch.FloatTensor([self.soc_20[idx]]),
            "target_soc100": torch.FloatTensor([self.soc_100[idx]]),
            "has_deep": self.has_deep[idx],
            "region": int(self.region[idx]),
            "year": year_out,
        }

    def _smart_augment(self, spatial_data: np.ndarray) -> np.ndarray:
        """
        ★ 修复3.2: 智能数据增强

        策略:
        - 各向同性特征(光谱波段、曲率、DEM、TWI、光谱指数等):
          可以安全地做翻转和旋转
        - 方向性特征(Aspect, Eastness, Northness, Hillshading):
          只做中心像素不变的增强(即不增强, 或只加微弱噪声)

        对于 5×5 的小 patch, 我们采用更温和的增强策略:
        - 50% 概率水平翻转 (仅各向同性通道)
        - 50% 概率垂直翻转 (仅各向同性通道)
        - 不做旋转 (5×5太小, 旋转后边角信息丢失严重)
        - 对所有通道添加微弱高斯噪声 (标准化后 std=0.02)
        """
        C, H, W = spatial_data.shape

        if len(self.directional_channels) > 0 and len(self.isotropic_channels) > 0:
            # 分离方向性和各向同性通道
            iso_idx = np.array(self.isotropic_channels)
            dir_idx = np.array(self.directional_channels)

            # 只对各向同性通道做几何增强
            if np.random.rand() > 0.5:
                spatial_data[iso_idx] = np.flip(spatial_data[iso_idx], axis=2)
            if np.random.rand() > 0.5:
                spatial_data[iso_idx] = np.flip(spatial_data[iso_idx], axis=1)
        else:
            # 如果没有指定方向性通道, 全部做增强 (兼容旧行为)
            if np.random.rand() > 0.5:
                spatial_data = np.flip(spatial_data, axis=2)
            if np.random.rand() > 0.5:
                spatial_data = np.flip(spatial_data, axis=1)

        # ★ 不做旋转 — 5×5 太小, 旋转弊大于利

        # 微弱高斯噪声 (所有通道, 数据已标准化所以 std=0.02 很温和)
        noise = np.random.randn(*spatial_data.shape).astype(np.float32) * 0.02
        spatial_data = spatial_data + noise

        return spatial_data


class ChannelWiseScaler:
    """对多通道栅格数据按通道独立标准化"""

    def __init__(self, n_channels: int):
        self.n_channels = n_channels
        self.means = np.zeros(n_channels, dtype=np.float64)
        self.stds = np.ones(n_channels, dtype=np.float64)

    def fit(self, X_flat: np.ndarray):
        for c in range(self.n_channels):
            vals = X_flat[:, c, :].flatten()
            self.means[c] = vals.mean()
            self.stds[c] = vals.std() + 1e-8
        return self

    def transform(self, X_flat: np.ndarray) -> np.ndarray:
        result = X_flat.copy().astype(np.float32)
        for c in range(self.n_channels):
            result[:, c, :] = (result[:, c, :] - self.means[c]) / self.stds[c]
        return result


# ============================================================
# K折交叉验证数据划分
# ============================================================

def create_kfold_dataloaders(
        npz_path: str,
        n_folds: int = 10,
        batch_size: int = 32,
        num_workers: int = 4,
        seed: int = 42,
        directional_channels: Optional[List[int]] = None,
) -> List[Dict[str, DataLoader]]:
    """从NPZ文件创建K折交叉验证的DataLoader列表"""
    data = np.load(npz_path, allow_pickle=True)
    spatial = data["spatial"]
    climate = data["climate"]
    soc_20 = data["soc_20"]
    soc_100 = data["soc_100"]
    has_deep = data["has_deep"]
    region = data["region"] if "region" in data else None
    year = data["year"] if "year" in data else None

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_loaders = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(spatial)):
        print(f"Fold {fold_idx + 1}/{n_folds}: "
              f"train={len(train_idx)}, val={len(val_idx)}")

        train_ds = SOCDataset(
            spatial=spatial[train_idx],
            climate=climate[train_idx],
            soc_20=soc_20[train_idx],
            soc_100=soc_100[train_idx],
            has_deep=has_deep[train_idx],
            region=region[train_idx] if region is not None else None,
            year=year[train_idx] if year is not None else None,
            fit_scalers=True,
            is_train=True,
            directional_channels=directional_channels,
        )

        val_ds = SOCDataset(
            spatial=spatial[val_idx],
            climate=climate[val_idx],
            soc_20=soc_20[val_idx],
            soc_100=soc_100[val_idx],
            has_deep=has_deep[val_idx],
            region=region[val_idx] if region is not None else None,
            year=year[val_idx] if year is not None else None,
            spatial_scaler=train_ds.spatial_scaler,
            climate_scaler=train_ds.climate_scaler,
            fit_scalers=False,
            is_train=False,
            directional_channels=directional_channels,
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

        fold_loaders.append({
            "train_loader": train_loader,
            "val_loader": val_loader,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "spatial_scaler": train_ds.spatial_scaler,
            "climate_scaler": train_ds.climate_scaler,
        })

    return fold_loaders


def create_paired_dataloader(
        npz_path: str,
        batch_size: int = 32,
        num_workers: int = 4,
        seed: int = 42,
        val_ratio: float = 0.15,
        directional_channels: Optional[List[int]] = None,
) -> Dict[str, DataLoader]:
    """仅使用配对样本创建DataLoader (Phase 2)"""
    data = np.load(npz_path, allow_pickle=True)
    has_deep = data["has_deep"]
    paired_mask = has_deep.astype(bool)

    spatial = data["spatial"][paired_mask]
    climate = data["climate"][paired_mask]
    soc_20 = data["soc_20"][paired_mask]
    soc_100 = data["soc_100"][paired_mask]
    has_deep_subset = has_deep[paired_mask]
    region = data["region"][paired_mask] if "region" in data else None
    year = data["year"][paired_mask] if "year" in data else None

    N = len(spatial)
    print(f"配对样点总数: {N}")

    if N == 0:
        print("警告: 没有配对样本! Phase 2将无法训练。")
        return {"train_loader": None, "val_loader": None}

    np.random.seed(seed)
    indices = np.random.permutation(N)
    n_val = max(int(N * val_ratio), 1)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_ds = SOCDataset(
        spatial=spatial[train_idx], climate=climate[train_idx],
        soc_20=soc_20[train_idx], soc_100=soc_100[train_idx],
        has_deep=has_deep_subset[train_idx],
        region=region[train_idx] if region is not None else None,
        year=year[train_idx] if year is not None else None,
        fit_scalers=True, is_train=True,
        directional_channels=directional_channels,
    )
    val_ds = SOCDataset(
        spatial=spatial[val_idx], climate=climate[val_idx],
        soc_20=soc_20[val_idx], soc_100=soc_100[val_idx],
        has_deep=has_deep_subset[val_idx],
        region=region[val_idx] if region is not None else None,
        year=year[val_idx] if year is not None else None,
        spatial_scaler=train_ds.spatial_scaler,
        climate_scaler=train_ds.climate_scaler,
        fit_scalers=False, is_train=False,
        directional_channels=directional_channels,
    )

    return {
        "train_loader": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        ),
        "val_loader": DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        ),
    }


def save_scalers(spatial_scaler, climate_scaler, path: str):
    with open(path, "wb") as f:
        pickle.dump({"spatial": spatial_scaler, "climate": climate_scaler}, f)


def load_scalers(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["spatial"], data["climate"]
