"""Monthly climate features and dataset adapter used by the SOC training scripts."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from module4_dataset import ChannelWiseScaler


def enrich_climate(climate_raw: np.ndarray) -> np.ndarray:
    """Convert monthly [temperature, precipitation] from [N, 12, 2] to [N, 12, 6]."""
    if climate_raw.ndim != 3 or climate_raw.shape[1:] != (12, 2):
        raise ValueError(f"Expected [N, 12, 2], got {climate_raw.shape}")
    tavg, pr = climate_raw[:, :, 0], climate_raw[:, :, 1]
    return np.stack([
        tavg,
        pr,
        tavg - tavg.mean(axis=1, keepdims=True),
        pr - pr.mean(axis=1, keepdims=True),
        np.cumsum(pr, axis=1) / (pr.sum(axis=1, keepdims=True) + 1e-6),
        tavg / (pr + 1.0),
    ], axis=-1).astype(np.float32)


class EnrichedClimateDS(Dataset):
    """Apply the study's spatial and climate scalers and return training tensors."""

    def __init__(self, spatial, climate_enriched, soc_20, soc_100, has_deep,
                 spatial_scaler=None, climate_scaler=None,
                 fit_scalers=False, is_train=False,
                 directional_channels=None, log_target=True):
        self.N = spatial.shape[0]
        self.is_train = is_train
        self.log_target = log_target
        self.directional_channels = directional_channels or []

        C = spatial.shape[1]
        spatial_flat = spatial.reshape(self.N, C, -1)
        if fit_scalers or spatial_scaler is None:
            spatial_scaler = ChannelWiseScaler(C)
            spatial_scaler.fit(spatial_flat)
        self.spatial_scaler = spatial_scaler
        self.spatial = spatial_scaler.transform(spatial_flat).reshape(spatial.shape)

        climate_flat = climate_enriched.reshape(self.N, -1)
        if fit_scalers or climate_scaler is None:
            climate_scaler = StandardScaler()
            climate_scaler.fit(climate_flat)
        self.climate_scaler = climate_scaler
        self.climate = climate_scaler.transform(climate_flat).reshape(climate_enriched.shape)

        self.soc_20 = soc_20.astype(np.float32)
        self.soc_100 = np.nan_to_num(soc_100, nan=0.0).astype(np.float32)
        self.has_deep = has_deep.astype(bool)
        self.isotropic_channels = sorted(set(range(C)) - set(self.directional_channels))

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        spatial = self.spatial[idx].copy()
        if self.is_train:
            spatial = self._augment(spatial)
        target = self.soc_20[idx]
        if self.log_target:
            target = np.log1p(max(target, 0.0))
        return {
            "spatial": torch.FloatTensor(spatial),
            "climate": torch.FloatTensor(self.climate[idx]),
            "target_soc20": torch.FloatTensor([target]),
            "target_soc100": torch.FloatTensor([self.soc_100[idx]]),
            "has_deep": self.has_deep[idx],
            "region": 0,
            "year": 0,
        }

    def _augment(self, spatial):
        if self.directional_channels and self.isotropic_channels:
            idx = np.array(self.isotropic_channels)
            if np.random.rand() > 0.5:
                spatial[idx] = np.flip(spatial[idx], axis=2)
            if np.random.rand() > 0.5:
                spatial[idx] = np.flip(spatial[idx], axis=1)
        else:
            if np.random.rand() > 0.5:
                spatial = np.flip(spatial, axis=2)
            if np.random.rand() > 0.5:
                spatial = np.flip(spatial, axis=1)
        noise = np.random.randn(*spatial.shape).astype(np.float32) * 0.02
        return spatial + noise
