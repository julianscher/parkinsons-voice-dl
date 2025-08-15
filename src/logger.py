import platform
import uuid
from typing import Dict, Any
import json
from pathlib import Path
import time
from datetime import datetime
import psutil
import torch
from cpuinfo import cpuinfo
from enum import Enum


def _get_device_info() -> Dict[str, Any]:
    """
    Basic system and hardware information.

    Returns:
        Dict[str, Any]: Dictionary containing properties.
    """
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "processor": cpuinfo.get_cpu_info().get('brand_raw', 'Unknown Processor'),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_frequency_mhz": psutil.cpu_freq().max,
        "total_memory_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "torch_gpu": torch.cuda.is_available(),
        "torch_num_threads": torch.get_num_threads(),
    }


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):

        if isinstance(obj, Enum):
            return obj.name

        if torch.is_tensor(obj):
            return obj.cpu().detach().numpy().tolist()

        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


class Logger:
    """
    Experiment logger for anomaly detection tasks.
    Handles training metrics, model configuration, and system information.
    """

    def __init__(self, log_dir: str, experiment_name: str) -> None:
        self.experiment_id = uuid.uuid4().hex.upper()
        print(f"Experiment ID: {self.experiment_id}")

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.experiment_dir = self.log_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        self.log = {
            "id": self.experiment_id,
            "log_created": datetime.now().isoformat(),
            "system_info": _get_device_info()
        }

    def restore_log(self, log: Dict[str, Any]) -> None:
        if self.log["config"] != log.get("config", {}):
            raise ValueError("Cannot restore log with different configuration.")
        self.experiment_id = log["id"]
        print(f"Restored log for experiment ID: {self.experiment_id}")
        self.log = log
        self._save()

    def _save(self) -> None:
        """Save logged metrics to disk."""
        metrics_path = self.experiment_dir / "log.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.log, f, indent=2, cls=CustomJSONEncoder)

    def log_config(self, config: Dict[str, Any]) -> None:
        """Log experiment configuration."""
        self.log["config"] = config
        self._save()

    def log_model_summary(self, model: torch.nn.Module) -> None:
        """Log model architecture summary."""
        self.log["model"] = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "architecture": str(model)
        }
        self._save()

    def log_trained_model(self, metrics: Dict[str, Any]) -> None:
        """Log test results."""
        data = {
            "timestamp": time.time(),
            **metrics
        }
        self.log["trained_model"] = data
        self._save()

    def log_test(self, metrics: Dict[str, Any]) -> None:
        """Log test results."""
        test_data = {
            "timestamp": time.time(),
            **metrics
        }
        self.log["test"] = test_data
        self._save()

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        if "train" not in self.log:
            self.log["train"] = []

        epoch_entry = None
        for entry in self.log["train"]:
            if entry["epoch"] == epoch:
                epoch_entry = entry
                break

        if epoch_entry:
            epoch_entry.update(metrics)
            epoch_entry["timestamp"] = time.time()
        else:
            epoch_data = {
                "epoch": epoch,
                "timestamp": time.time(),
                **metrics
            }
            self.log["train"].append(epoch_data)

        self._save()

    def log_checkpoints_metadata(self, metadata: Dict[str, Any], keep_last_k: int) -> None:
        checkpoints_metadata_path = self.experiment_dir / "checkpoints_metadata.json"
        checkpoints_list = []

        if checkpoints_metadata_path.exists():
            try:
                with open(checkpoints_metadata_path, 'r') as f:
                    checkpoints_list = json.load(f)
                if not isinstance(checkpoints_list, list):
                    checkpoints_list = []
            except json.JSONDecodeError:
                checkpoints_list = []

        current_path = metadata.get('path', '')
        existing_index = None

        for i, entry in enumerate(checkpoints_list):
            if entry.get('path', '') == current_path:
                existing_index = i
                break

        if existing_index is not None:
            checkpoints_list[existing_index] = metadata
        else:
            checkpoints_list.append(metadata)

        if len(checkpoints_list) > keep_last_k:
            checkpoints_list = checkpoints_list[-keep_last_k:]

        with open(checkpoints_metadata_path, 'w') as f:
            json.dump(checkpoints_list, f, indent=2, cls=CustomJSONEncoder)

    def save_trained_model(self, state_dict) -> None:
        model_path = self.experiment_dir / f"trained_model_{self.experiment_id}.pt"
        torch.save(state_dict, model_path)
