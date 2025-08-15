import time
from abc import ABC, abstractmethod
from typing import Optional, Literal, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm

from src.checkpoint_manager import CheckpointManager
from src.logger import Logger


class BaseTrainer(ABC):
    def __init__(self, model: nn.Module, device: str, logger, checkpoint_manager):
        self.model = model
        self.device = device
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager

    @abstractmethod
    def train(self, **kwargs):
        """Train the model """
        pass

    @abstractmethod
    def validate(self, **kwargs):
        """Validate the model on a validation set."""
        pass

    @abstractmethod
    def test(self, **kwargs):
        """Evaluate the model on a test set."""
        pass

    @abstractmethod
    def predict(self, X_batch: torch.Tensor, y_batch: torch.Tensor = None, **kwargs):
        """Run inference using the trained model."""
        pass


class Trainer(BaseTrainer):
    def __init__(self,
                 model: nn.Module,
                 criterion: torch.nn.modules.loss,
                 train_loader: DataLoader,
                 val_loader: DataLoader = None,
                 test_loader: DataLoader = None,
                 optimizer: Optimizer = None,
                 max_grad_norm: float = None,
                 lr_scheduler: _LRScheduler = None,
                 device: str = None,
                 logger: Optional[Logger] = None,
                 checkpoint_manager: Optional[CheckpointManager] = None,
                 runner=None):

        super().__init__(model=model, device=str(device), logger=logger, checkpoint_manager=checkpoint_manager)

        self.criterion = criterion
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        self.lr_scheduler = lr_scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager
        self.runner = runner

        self.best_model_metric = getattr(runner.args, "best_model_metric", "mae")
        self.best_model_metric_value = None
        self.best_model_state_dict = None

    def train(self, num_epochs: int, checkpoint_metadata: Optional[Dict[str, Any]] = None) -> None:
        self.model.train()
        start_epoch = checkpoint_metadata["epoch"] if checkpoint_metadata else 0

        if checkpoint_metadata:
            self.best_model_metric_value = checkpoint_metadata["best_model_state"]["best_model_metric_value"]
            self.best_model_state_dict = checkpoint_metadata["best_model_state"]["best_model_state_dict"]
            if self.runner.is_master():
                print(f"Resuming training from epoch {start_epoch}")
        else:
            self.checkpoint_manager.save(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.lr_scheduler,
                epoch=-1,
                best_model_state={"best_model_metric_value": self.best_model_metric_value,
                                  "best_model_state_dict": self.best_model_state_dict},
                log=self.logger.log,
                use_ray=False,
            )

        for epoch in range(start_epoch, num_epochs):
            self._run_epoch(epoch)

            if self.runner.use_ddp:
                torch.distributed.barrier()

            self.validate(epoch=epoch)

            if self.runner.use_ddp:
                torch.distributed.barrier()

        if self.runner.is_master() and self.logger and self.best_model_state_dict is not None:
            self.logger.save_trained_model(self.best_model_state_dict)
            self.logger.log_trained_model({
                f"best_{self.best_model_metric}_model": self.best_model_metric_value
            })

    def validate(self, epoch: int):
        if self.val_loader is None:
            raise ValueError("Validation loader is not provided.")
        return self._evaluate(self.val_loader, epoch)

    def test(self):
        if self.test_loader is None:
            raise ValueError("Test loader is not provided.")
        return self._evaluate(self.test_loader, only_master=True)

    def predict(self, X_batch: torch.Tensor, y_batch: torch.Tensor = None, **kwargs):
        self.model.eval()
        with torch.no_grad():
            X_batch = X_batch.to(self.device)
            return self.model(X_batch)

    def _run_epoch(self, epoch: int):
        pbar = tqdm(total=len(self.train_loader), desc=f"Epoch {epoch:5d} T", leave=False, ncols=100) \
            if not self.runner.args.slurm else None

        if self.runner.use_ddp:
            self.train_loader.sampler.set_epoch(epoch)

        train_start = time.perf_counter()
        batch_losses = []
        all_predictions, all_targets = [], []

        for batch_idx, batch in enumerate(self.train_loader):
            source = batch["X"].to(self.device, non_blocking=True)
            targets = batch["Y"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            output = self.model(source)
            batch_loss = self.criterion(output, targets)
            all_predictions.append(output.cpu())
            all_targets.append(targets.cpu())

            batch_losses.append(batch_loss.item())
            batch_loss.backward()
            if self.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            if self.lr_scheduler:
                self.lr_scheduler.step()

            if pbar: pbar.update(1)

        if pbar: pbar.close()

        if self.runner.use_ddp:
            torch.distributed.barrier()

        train_time_taken = time.perf_counter() - train_start
        episode_loss = np.mean(batch_losses)
        y_pred = torch.cat(all_predictions).detach().numpy()
        y_true = torch.cat(all_targets).detach().numpy()

        if self.runner.is_master() and self.logger:
            metric_funcs = self.runner.logging_metrics
            results = {"train_" + name: func(y_true, y_pred) for name, func in metric_funcs.items()}
            results["train_loss"] = episode_loss
            results["train_time_taken"] = train_time_taken
            self.logger.log_epoch(epoch, results)

        if self.runner.is_master():
            print(f"Epoch {epoch:5d} | Loss Train: {episode_loss:0.6f} | Train Time: {train_time_taken:0.2f}s")

    def _evaluate(self, loader: DataLoader, epoch: Optional[int] = None, only_master: bool = False):
        if epoch is None and self.best_model_state_dict:
            self.model.load_state_dict(self.best_model_state_dict)

        pbar = tqdm(total=len(loader), desc=f"{'Epoch %5d V' % epoch if epoch is not None else 'Testing     '}",
                    leave=False, ncols=100) if not self.runner.args.slurm else None

        self.model.eval()
        total_loss = 0
        all_predictions, all_targets = [], []

        with torch.no_grad():
            for batch in loader:
                if not isinstance(batch, dict):
                    raise ValueError(f"Unsupported batch type: {type(batch)}")

                source, targets = batch['X'].to(self.device), batch['Y'].to(self.device)
                output = self.model(source)
                loss = self.criterion(output, targets)

                total_loss += loss.item()
                all_predictions.append(output.cpu())
                all_targets.append(targets.cpu())
                if pbar: pbar.update(1)

        if pbar: pbar.close()

        total_loss /= len(loader)
        y_pred = torch.cat(all_predictions)
        y_true = torch.cat(all_targets)

        if self.runner.use_ddp and not only_master:
            torch.distributed.barrier()

        if self.runner.is_master():
            metric_funcs = self.runner.logging_metrics
            results = {name: func(y_true, y_pred) for name, func in metric_funcs.items()}
            results["loss"] = total_loss

            if self.checkpoint_manager and epoch is not None and epoch % self.runner.args.save_every == 0:
                self.checkpoint_manager.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.lr_scheduler,
                    epoch=epoch,
                    best_model_state={"best_model_metric_value": self.best_model_metric_value,
                                     "best_model_state_dict": self.best_model_state_dict},
                    log=self.logger.log,
                    use_ray=self.runner.args.use_ray,
                    ray_log=results,
                )

            if epoch is not None:
                new_score = results.get(self.best_model_metric)
                if new_score is not None and (self.best_model_metric_value is None or new_score > self.best_model_metric_value):
                    self.best_model_metric_value = new_score
                    self.best_model_state_dict = self.model.state_dict()

            if self.logger:
                if epoch is not None:
                    self.logger.log_epoch(epoch, {f"valid_{k}": v for k, v in results.items()})
                else:
                    self.logger.log_test({f"test_{k}": v for k, v in results.items()})

            split = "Val" if epoch is not None else "Tst"
            metrics_str = f"{'Epoch %5d' % epoch if epoch is not None else 'Test':<12} | Loss {split}: {total_loss:0.6f}"
            for name, val in results.items():
                if name != "loss":
                    metrics_str += f" | {name.capitalize()}: {val:.4f}"

            print(metrics_str)



