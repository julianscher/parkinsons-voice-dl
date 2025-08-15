from typing import Tuple, Callable, List, Union, Dict

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.data.transforms import StandardScaler, Compose, MinMaxScaler, DimensionalityReduction, FeatureReorder


class ParkinsonDataset(Dataset):
    def __init__(self, csv_file: str, targets: Union[List[str], str] = None, exclude_cols: List[str] = None,
                 transform: Callable = None):
        self.data_frame = pd.read_csv(csv_file)

        self.target_cols = ["motor_UPDRS", "total_UPDRS"]
        self.exclude_cols = exclude_cols if exclude_cols else []
        self.targets = targets

        self.feature_cols = [
            col for col in self.data_frame.columns
            if col not in self.target_cols + self.exclude_cols
        ]

        self.transform = transform
        self._fit_transform_if_needed()

    def _fit_transform_if_needed(self):
        features_df = self.data_frame[self.feature_cols]

        if isinstance(self.transform, (StandardScaler, MinMaxScaler, DimensionalityReduction)):
            self.transform.fit(features_df)
        elif isinstance(self.transform, Compose):
            # Certain transformations have to be applied in a specific order to work
            reorder_steps = [t for t in self.transform.transforms if isinstance(t, FeatureReorder)]
            dr_steps = [t for t in self.transform.transforms if isinstance(t, DimensionalityReduction)]
            other_steps = [t for t in self.transform.transforms if not isinstance(t, (FeatureReorder, DimensionalityReduction))]
            self.transform.transforms = reorder_steps + dr_steps + other_steps

            for t in self.transform.transforms:
                if isinstance(t, (StandardScaler, MinMaxScaler, DimensionalityReduction)):
                    t.fit(features_df)
                    if isinstance(t, DimensionalityReduction):
                        features_df = t.data_reduced

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if torch.is_tensor(idx):
            idx = idx.item()

        features = self.data_frame.loc[idx, self.feature_cols].values.astype(float)
        features = torch.tensor(features, dtype=torch.float32)

        if isinstance(self.targets, str):
            targets = self.data_frame.loc[idx, self.targets]
            targets = torch.tensor(targets, dtype=torch.float32)
        else:
            targets = self.data_frame.loc[idx, self.target_cols].values.astype(float)
            targets = torch.tensor(targets, dtype=torch.float32)

        if targets.ndim == 0:
            targets = targets.reshape(-1)

        sample = {'idx': idx, 'X': features, 'Y': targets}

        if self.transform:
            sample = self.transform(sample)

        return sample
