import argparse
import importlib
import os
import pathlib
import random
import sys
from pathlib import Path
from typing import Tuple

import yaml
import torch
import numpy as np
from scipy.stats import stats
from seaborn.algorithms import bootstrap


def get_results_path(results_path=None):
    return Path(os.path.join(Path(__file__).parent.parent, "results"))  \
        if not results_path else results_path


def get_resources_path():
    return Path(os.path.join(Path(__file__).parent.parent, "resources"))


def get_project_root_path():
    return Path(__file__).parent.parent

def get_configs_path():
    return Path(os.path.join(get_project_root_path(), "configs"))

def get_data_path():
    return Path(os.path.join(get_project_root_path(), "data"))


def set_seed(seed: int=None):
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)


CUSTOM_TYPE_KEYS = {
}


def load_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    if args.config:
        print(f"Loading arguments from {args.config}")
        config_path = pathlib.Path(get_project_root_path()) / "configs" / args.config
        if not config_path.suffix:
            config_path = config_path.with_suffix(".yml")
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        config_name = config.get("name")
        filename_without_ext = config_path.stem
        if config_name and config_name != filename_without_ext:
            raise ValueError(f"Configuration name '{config_name}' does not match filename '{filename_without_ext}'")

        base_config_name = config.get("base_config")
        if base_config_name:
            base_path = pathlib.Path(get_project_root_path()) / "configs" / base_config_name
            if not base_path.suffix:
                base_path = base_path.with_suffix(".yml")
            with open(base_path, "r") as f:
                base_config = yaml.load(f, Loader=yaml.FullLoader)
            base_config.update(config)
            config = base_config

        none_keys = {key: None for key, value in config.items() if value == "None"}
        config.update(none_keys)

        for key, target_type in CUSTOM_TYPE_KEYS.items():
            if key in config and config[key] is not None:
                config[key] = target_type(config[key])


        parser.set_defaults(**config)
        args = parser.parse_args()  # CLI overrides YAML

    return args


def str_to_bool(value) -> bool:
    if isinstance(value, bool):
        return value

    if value.lower() in ('true', '1', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'no'):
        return False
    else:
        raise ValueError(f"Invalid boolean value: {value}")


def calculate_confidence_interval(data, use_bootstrap: bool, confidence: float = 0.95) -> Tuple[float, float, float, float]:
    mean = np.mean(data)

    if use_bootstrap:
        boot_means = bootstrap(data, n_boot=1000, seed=0)
        alpha = (1 - confidence) / 2
        lower_bound = np.percentile(boot_means, 100 * alpha)
        upper_bound = np.percentile(boot_means, 100 * (1 - alpha))
        margin = (upper_bound - lower_bound) / 2
    else:
        sem = stats.sem(data)
        margin = sem * stats.t.ppf((1.0 + confidence) / 2.0, len(data) - 1.0)
        lower_bound = mean - margin
        upper_bound = mean + margin

    return mean, margin, lower_bound, upper_bound


def load_class(file_path: str, class_name: str):
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, class_name):
        raise AttributeError(f"Class '{class_name}' not found in {file_path}")

    return getattr(module, class_name)
