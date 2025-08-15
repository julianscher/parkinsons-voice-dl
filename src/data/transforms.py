import argparse
from typing import Dict, Union, List, Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA, TruncatedSVD
from torch import Tensor
from torch.utils.data import Dataset

class ToTensor:
    def __call__(self, sample: Dict[str, np.array]) -> Dict[str, Tensor]:
        features, targets = sample['X'], sample['Y']
        return {
            'idx': sample['idx'],
            'X': torch.tensor(features, dtype=torch.float32),
            'Y': torch.tensor(targets, dtype=torch.float32)
        }

class MinMaxScaler:
    """Min-Max normalization of features."""
    def __init__(self, feature_min: Tensor = None, feature_max: Tensor = None):
        self.feature_min = feature_min
        self.feature_max = feature_max

    def fit(self, data: Union[pd.DataFrame, np.ndarray, Tensor]):
        data_np = _data_to_numpy(data)

        self.feature_min = torch.tensor(data_np.min(axis=0), dtype=torch.float32)
        self.feature_max = torch.tensor(data_np.max(axis=0), dtype=torch.float32)

    def __call__(self, sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if self.feature_min is None or self.feature_max is None:
            raise RuntimeError("MinMaxScaler must be fitted before calling.")

        features = sample['X']
        scaled = (features - self.feature_min) / (self.feature_max - self.feature_min + 1e-8)
        return {
            'idx': sample['idx'],
            'X': scaled,
            'Y': sample['Y']
        }

class StandardScaler:
    """Standardizes features to zero mean and unit variance."""
    def __init__(self, mean: Tensor = None, std: Tensor = None):
        self.mean = mean
        self.std = std

    def fit(self, data: Union[pd.DataFrame, np.ndarray, Tensor]):
        data_np = _data_to_numpy(data)

        self.mean = torch.tensor(data_np.mean(axis=0), dtype=torch.float32)
        self.std = torch.tensor(data_np.std(axis=0), dtype=torch.float32)

    def __call__(self, sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if self.mean is None or self.std is None:
            raise RuntimeError("StandardScaler must be fitted before calling.")

        features = sample['X']
        if not isinstance(features, Tensor):
            features = torch.tensor(features, dtype=torch.float32)

        scaled = (features - self.mean) / (self.std + 1e-8)
        return {
            'idx': sample['idx'],
            'X': scaled,
            'Y': sample['Y']
        }

class DimensionalityReduction:
    """Uses techniques to identify and remove features with low variance."""
    def __init__(self, method: str = "pca", n_components: int = 2):
        self.method = method
        self.n_components = n_components

    def fit(self, data: Union[pd.DataFrame, np.ndarray, Tensor]) -> None:
        data_np = _data_to_numpy(data)

        if self.method == "pca":
            pca = PCA(n_components=self.n_components)
            data_reduced = pca.fit_transform(data_np)
        elif self.method == "svd":
            svd = TruncatedSVD(n_components=self.n_components)
            data_reduced = svd.fit_transform(data_np)
        else:
            data_reduced = data_np

        self.data_reduced = data_reduced

    def __call__(self, sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if self.data_reduced is None:
            raise RuntimeError("DimensionalityReduction must be fitted before calling.")

        features, targets = sample['X'], sample['Y']
        sample_idx = sample['idx']

        if self.method in ("pca", "svd"):
            reduced_features = self.data_reduced[sample_idx]
        else:
            reduced_features = features

        return {
            'idx': sample_idx,
            'X': torch.tensor(reduced_features, dtype=torch.float32),
            'Y': targets
        }


class NaNToNum:
    """Removes NaN values and replaces them with zeros."""
    def __call__(self, sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
        features, targets = sample['X'], sample['Y']
        return {
            'idx': sample['idx'],
            'X': torch.nan_to_num(features),
            'Y': torch.nan_to_num(targets)
        }

class FeatureReorder:
    def __init__(self, new_order: List[int]):
        self.new_order = new_order

    def __call__(self, sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
        features, targets = sample['X'], sample['Y']
        reordered_features = features[self.new_order]
        return {'idx': sample['idx'], 'X': reordered_features, 'Y': targets}


class Compose:
    """Composes several transforms together."""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample

def get_transforms(transforms_args: Union[str, List[Union[str, Dict[str, Any]]]]):
    if transforms_args is None:
        return None
    if isinstance(transforms_args, str):
        transforms_args = [transforms_args]

    transforms_map = {
        "ToTensor": ToTensor,
        "MinMaxScaler": MinMaxScaler,
        "StandardScaler": StandardScaler,
        "NaNToNum": NaNToNum,
        "FeatureReorder": FeatureReorder,
        "DimensionalityReduction": DimensionalityReduction,
    }

    transforms_list = []
    for t in transforms_args:
        if isinstance(t, str):
            if t not in transforms_map:
                raise ValueError(f"Unsupported transform: {t}")
            transforms_list.append(transforms_map[t]())
        elif isinstance(t, dict):
            # Dict must be: {"name": ..., "args": ...}
            name = t.get("name")
            args = t.get("args", {})
            if name not in transforms_map:
                raise ValueError(f"Unsupported transform: {name}")
            transforms_list.append(transforms_map[name](**args))
        else:
            raise TypeError(f"Invalid transform format: {t}")

    return Compose(transforms_list)


def _data_to_numpy(data: Union[pd.DataFrame, np.ndarray, Tensor]) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        data_np = data.values
    elif isinstance(data, np.ndarray):
        data_np = data
    elif isinstance(data, Tensor):
        data_np = data.cpu().numpy()
    else:
        raise TypeError(f"Unsupported type for fit(): {type(data)}")

    return data_np
