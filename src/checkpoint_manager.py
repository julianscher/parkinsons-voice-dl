import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Union

import ray
import torch
from datetime import datetime

from ray import tune

from src.logger import Logger
from ray.tune import Checkpoint, get_checkpoint

from src.utils import get_results_path


class CheckpointManager:
    """
    Handles model checkpointing and restoration.
    """

    def __init__(self,
                 save_dir: str,
                 experiment_name: str,
                 logger: Logger,
                 save_every: int = 1000,
                 keep_last_k: int = 5) -> None:
        """
        Args:
            save_dir: Directory to save checkpoints
            experiment_name: Name of the experiment
            logger: Logger instance
            save_every: Save checkpoint every N steps
            keep_last_k: Number of latest checkpoints to keep
        """
        if logger is None:
            raise ValueError("Logger must be provided for CheckpointManager.")

        self.save_dir = Path(save_dir) / experiment_name / "checkpoints"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_every = save_every
        self.keep_last_k = keep_last_k
        self.logger = logger
        self.current_step = 0

    def save(self,
             model: torch.nn.Module,
             optimizer: torch.optim.Optimizer,
             scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
             epoch: int,
             best_model_state: Dict[str, Any],
             log: Dict[str, Any],
             use_ray: bool,
             ray_log: Dict[str, any] = None) -> Union[str, Checkpoint]:
        """
        Save the entire trainer object with all variables and states.

        Returns:
            str: Path to saved checkpoint
        """
        checkpoint_data = {
            'epoch': epoch,
            'log': log,
            'net_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_model_state': best_model_state,
            'timestamp': datetime.now().isoformat()
        }


        if use_ray:
            tmp_path = f"{get_results_path()}/tmp/"
            if not os.path.exists(tmp_path):
                os.makedirs(tmp_path)

            with tempfile.TemporaryDirectory(dir=tmp_path) as checkpoint_dir:
                torch.save(checkpoint_data, Path(checkpoint_dir) / "checkpoint.pt")

                checkpoint = Checkpoint.from_directory(checkpoint_dir)
                tune.report(
                    {"loss": ray_log["loss"], "accuracy": ray_log.get("accuracy", 0.0)},
                    checkpoint=checkpoint,
                )

        checkpoint_path = self.save_dir / f"checkpoint_epoch{epoch}.pt"
        torch.save(checkpoint_data, checkpoint_path)

        self._update_checkpoint_history()

        self.logger.log_checkpoints_metadata({
            'path': str(checkpoint_path),
            'epoch': epoch,
            'timestamp': checkpoint_data['timestamp']
        }, keep_last_k=self.keep_last_k)

        return str(checkpoint_path)

    def find_latest_checkpoint(self) -> Optional[str]:
        """
        Find the latest checkpoint based on the saved files.

        Returns:
            str: Path to the latest checkpoint or None if no checkpoints exist
        """
        checkpoints = list(self.save_dir.glob("*.pt"))
        if not checkpoints:
            return None
        latest_checkpoint = max(checkpoints, key=lambda x: x.stat().st_mtime)
        return str(latest_checkpoint)

    def load(self,
             checkpoint_path: str,
             logger: Logger,
             device: str,
             model: torch.nn.Module,
             optimizer: Optional[torch.optim.Optimizer] = None,
             scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> Dict[str, Any]:
        """
        Load model checkpoint.

        Returns:
            Dict containing checkpoint metadata
        """

        ray_ckpt = get_checkpoint()
        if ray_ckpt:
            checkpoint_path = Path(ray_ckpt.to_directory()) / "checkpoint.pt"

        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)

        logger.restore_log(checkpoint['log'])

        model.load_state_dict(checkpoint['net_state_dict'])

        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return {
            'epoch': checkpoint['epoch'],
            'best_model_state': checkpoint['best_model_state'],
        }

    def _update_checkpoint_history(self) -> None:
        checkpoints = list(self.save_dir.glob("*.pt"))
        checkpoints.sort(key=lambda x: x.stat().st_mtime)

        if len(checkpoints) > self.keep_last_k:
            checkpoints_to_delete = checkpoints[:-self.keep_last_k]

            for old_checkpoint in checkpoints_to_delete:
                if old_checkpoint.exists() and old_checkpoint.is_file():
                    old_checkpoint.unlink()


