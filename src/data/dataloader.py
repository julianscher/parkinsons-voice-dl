from typing import Tuple, List, Union, Optional, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler, random_split, Subset

from src.data.parkinson import ParkinsonDataset
from src.data.transforms import get_transforms
from src.utils import get_data_path


def prepare_dataloader(dataset: Dataset, batch_size: int, shuffle: bool, use_ddp: bool) -> DataLoader:
    use_pin_memory = torch.cuda.is_available()

    if use_ddp:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False
    else:
        sampler = None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=use_pin_memory,
        shuffle=shuffle,
        sampler=sampler,
    )

def get_parkinson_dataloaders(
    csv_path: str,
    targets: Union[list, str],
    batch_size: int,
    splits: List[float],
    split_type: str,
    exclude_cols: Optional[list] = None,
    transforms_args: Union[str, List[str]] = None,
    use_ddp: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    full_dataset = ParkinsonDataset(
        csv_file=csv_path,
        targets=targets,
        exclude_cols=exclude_cols,
        transform=get_transforms(transforms_args),
    )

    if split_type == "random_split":
        train_dataset, val_dataset, test_dataset = _random_split(splits, full_dataset)
    elif split_type == "subject_wise_split":
        train_dataset, val_dataset, test_dataset = _subject_wise_split(csv_path, splits, full_dataset)
    else:
        raise ValueError(f"{split_type} is not a valid split type")

    train_loader = prepare_dataloader(train_dataset, batch_size, shuffle=True, use_ddp=use_ddp)
    val_loader = prepare_dataloader(val_dataset, batch_size, shuffle=False, use_ddp=use_ddp)
    test_loader = prepare_dataloader(test_dataset, batch_size, shuffle=False, use_ddp=use_ddp)

    return train_loader, val_loader, test_loader

def get_dataloaders(args, use_ddp=False):
    if args.set == "parkinson":
        return get_parkinson_dataloaders(
            csv_path=get_data_path() / "parkinson" / "parkinsons_updrs.data",
            targets=args.targets,
            batch_size=args.batch_size,
            splits=args.splits,
            split_type=args.split_type,
            exclude_cols=args.exclude_cols,
            transforms_args=args.transforms,
            use_ddp=use_ddp
        )
    else:
        raise ValueError(f"Unsupported dataset type: {args.set}")


def _random_split(splits: List[float], full_dataset: ParkinsonDataset) \
        -> tuple[Subset[Any], Subset[Any], Subset[Any]]:
    train_size, val_size, test_size = splits[:3]

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    return train_dataset, val_dataset, test_dataset


def _subject_wise_split(csv_path: str, splits: List[float], full_dataset: ParkinsonDataset) \
    -> tuple[Subset[Any], Subset[Any], Subset[Any]]:

    df = pd.read_csv(csv_path)
    subjects = df["subject#"].values
    unique_subjects = np.unique(subjects)

    rng = np.random.RandomState(42)
    rng.shuffle(unique_subjects)

    if len(splits) < 3:
        raise ValueError("`splits` must have at least three elements: [train, val, test].")

    s_train, s_val, s_test = splits[:3]

    def to_subject_counts(st: float, sv: float, ss: float, n_subj: int):
        total = st + sv + ss
        if total != 1:
            raise ValueError("`splits` must sum up to 1.")
        n_train = int(round(st * n_subj))
        n_val = int(round(sv * n_subj))
        n_test = n_subj - n_train - n_val
        # Avoid empty splits
        if n_subj >= 3:
            if n_train == 0: n_train, n_test = 1, max(0, n_test - 1)
            if n_val == 0: n_val, n_test = 1, max(0, n_test - 1)
            if n_test == 0: n_test, n_val = 1, max(0, n_val - 1)
        return n_train, n_val, n_test

    n_subj = len(unique_subjects)
    n_train, n_val, n_test = to_subject_counts(s_train, s_val, s_test, n_subj)

    train_subjects = set(unique_subjects[:n_train])
    val_subjects = set(unique_subjects[n_train:n_train + n_val])
    test_subjects = set(unique_subjects[n_train + n_val:n_train + n_val + n_test])

    train_idx = df.index[df["subject#"].isin(train_subjects)].tolist()
    val_idx = df.index[df["subject#"].isin(val_subjects)].tolist()
    test_idx = df.index[df["subject#"].isin(test_subjects)].tolist()

    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)
    test_dataset = Subset(full_dataset, test_idx)

    return train_dataset, val_dataset, test_dataset
