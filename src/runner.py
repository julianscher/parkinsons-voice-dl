import argparse
import os
from functools import partial
from types import SimpleNamespace

import torch
from ray import tune
from ray.tune.schedulers import ASHAScheduler, FIFOScheduler, HyperBandScheduler, MedianStoppingRule
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, precision_score, recall_score, roc_auc_score, \
    r2_score
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.data.dataloader import get_dataloaders
from src.logger import Logger
from src.checkpoint_manager import CheckpointManager
from src.trainer import Trainer
from src.utils import set_seed, load_class, get_project_root_path


class Runner:
    """Handles execution of an experiment run."""
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.seed = args.seed
        self.use_ddp = args.use_ddp
        self.init_method = args.init_method # Initialize the distributed process group (e.g. "env://" uses environment variables)
        self.ddp_initialized = False
        self.local_rank = 0
        self.global_rank = 0
        self.world_size = 1
        self.device = args.device
        self.logger = None
        self.checkpoint_manager = None

    def run(self, config=None) -> None:
        """Execute the experiment."""
        self._upload_ray_config(config)

        set_seed(self.seed)

        if self.args.logging:
            self.logger = Logger(
                log_dir=self.args.log_dir,
                experiment_name=f"{self.args.name}_{self.args.seed}"
            )
            self._init_logging_metrics()
        else:
            print("Logging is disabled. No logs will be saved.")

        if self.args.checkpointing:
            if self.logger is None:
                raise ValueError("Logger must be provided for CheckpointManager.")
            self.checkpoint_manager = CheckpointManager(
                save_dir=self.args.log_dir,
                experiment_name=f"{self.args.name}_{self.args.seed}",
                save_every=self.args.save_every,
                keep_last_k=5,
                logger=self.logger
            )
        else:
            print("Checkpointing is disabled. No checkpoints will be saved.")

        if self.logger is not None:
            self.logger.log_config(vars(self.args))

        self.device = self._ddp_setup()

        train_loader, val_loader, test_loader = self._init_datasets()
        model = self._init_model(train_loader)
        criterion = self._init_criterion()
        optimizer = self._init_optimizer(model)
        scheduler = self._init_scheduler(optimizer)
        if self.logger is not None:
            self.logger.log_model_summary(model)

        trainer = Trainer(
            model=model,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            max_grad_norm=self.args.max_grad_norm,
            lr_scheduler=scheduler,
            device=self.device,
            runner=self,
            logger=self.logger,
            checkpoint_manager=self.checkpoint_manager
        )

        if self.checkpoint_manager is not None:
            checkpoint_path = self.checkpoint_manager.find_latest_checkpoint()
            if checkpoint_path is None:
                trainer.train(self.args.num_epochs)
            else:
                checkpoint_metadata = self.checkpoint_manager.load(checkpoint_path, self.logger, self.device, model,
                                                                   optimizer, scheduler)
                trainer.train(self.args.num_epochs, checkpoint_metadata)
        else:
            trainer.train(self.args.num_epochs)

        if self.use_ddp and torch.distributed.is_initialized():
            torch.distributed.barrier()

        if self.is_master():
            trainer.test()

        if self.use_ddp and torch.distributed.is_initialized():
            torch.distributed.barrier()
            self._cleanup()

    def _ddp_setup(self):
        """Initialize DDP environment and select device."""
        if self.use_ddp:
            print("Setting up DDP...")
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.global_rank = int(os.environ["RANK"])
            self.world_size = int(os.environ["WORLD_SIZE"])

            if torch.cuda.is_available():
                self.backend = "nccl"
            else:
                self.backend = "gloo"

            dist.init_process_group(backend=self.backend, init_method=self.init_method)
            self.ddp_initialized = True

            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
                self.device = f"cuda:{self.local_rank}"
        else:
            print("Running without DDP...")

        print(f"Using device: {self.device} (backend: {getattr(self, 'backend', 'N/A')})")
        return self.device

    def _wrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """Wrap the model in DDP if needed."""
        model = model.to(self.device)
        if self.use_ddp:
            if self.device.startswith("cuda"):
                return DDP(model, device_ids=[self.local_rank])
            else:
                return DDP(model)
        return model

    def _cleanup(self):
        """Destroy the process group after DDP training."""
        if self.ddp_initialized:
            dist.destroy_process_group()

    def is_master(self):
        return not self.use_ddp or self.global_rank == 0 and self.local_rank == 0

    def _init_datasets(self):
        return get_dataloaders(
            args=self.args,
            use_ddp=self.use_ddp
        )

    def _init_model(self, train_loader: DataLoader):
        sample = next(iter(train_loader))
        features = sample['X'] if isinstance(sample, dict) else sample[0]

        # Dynamically determine input dimension
        if features.dim() == 3:  # [B, T, F]
            in_dim = features.shape[1] * features.shape[2]
        elif features.dim() == 2:  # [B, F]
            in_dim = features.shape[1]
        else:
            raise ValueError(f"Unsupported feature shape: {features.shape}")

        model_args = {k: v for d in self.args.model_args for k, v in d.items()}
        model_args["in_dim"] = in_dim
        model_args["args"] = self.args

        ModelClass = load_class(f"{get_project_root_path()}/src/model/__init__.py", self.args.model_class)

        model = self._wrap_model(ModelClass(**model_args))

        print("Model running on device: {}".format(next(model.parameters()).device))
        return model

    def _init_criterion(self):
        print(f"Using loss criterion: {self.args.criterion}")
        if self.args.criterion == "mse":
            return nn.MSELoss()
        elif self.args.criterion == "mae":
            return nn.L1Loss()
        else:
            raise ValueError(f"Unsupported criterion: {self.args.criterion}.")

    def _init_optimizer(self, model: torch.nn.Module):
        print(f"Initializing optimizer: {self.args.optimizer}")
        if self.args.optimizer == "sgd":
            return torch.optim.SGD(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.args.lr,
                momentum=self.args.momentum,
                weight_decay=self.args.weight_decay,
                nesterov=self.args.nesterov,
            )
        elif self.args.optimizer == "adam":
            return torch.optim.Adam(
                model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay)
        else:
            raise ValueError(f"Specified optimizer {self.args.optimizer} is not supported.")

    def _init_scheduler(self, optimizer: Optimizer):
        print(f"Initializing learning rate scheduler: {self.args.lr_scheduler}")
        if self.args.lr_scheduler == "step":
            return StepLR(
                optimizer,
                step_size=self.args.lr_step_size,
                gamma=self.args.lr_gamma
            )
        elif self.args.lr_scheduler == "exponential":
            return ExponentialLR(
                optimizer,
                gamma=self.args.lr_gamma
            )
        elif self.args.lr_scheduler == "cosine":
            return CosineAnnealingLR(
                optimizer,
                T_max=self.args.num_epochs,
                eta_min=self.args.min_lr
            )

        elif self.args.lr_scheduler in ["none", ""]:
            return None

        else:
            raise ValueError(f"Specified lr scheduler {self.args.lr_scheduler} is not supported.")

    def _init_logging_metrics(self):
        print(f"Initializing logging metrics: {self.args.logging_metrics}")
        metrics = {
            "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, zero_division=0),
            "accuracy": lambda y_true, y_pred: accuracy_score(y_true, y_pred),
            "mae": lambda y_true, y_pred: mean_absolute_error(y_true, y_pred),
            "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, zero_division=0),
            "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, zero_division=0),
            "roc_auc_score": lambda y_true, y_pred: roc_auc_score(y_true, y_pred, multi_class="ovr"),
            "r2_score": lambda y_true, y_pred: r2_score(y_true, y_pred),
        }

        logging_metrics = {}
        for name in self.args.logging_metrics:
            if name not in metrics:
                raise ValueError(f"Specified logging metric {name} is not supported.")
            logging_metrics[name] = metrics[name]

        if self.args.best_model_metric not in logging_metrics.keys():
            print("Adding best model metric to logging metrics.")
            logging_metrics[self.args.best_model_metric] = metrics[self.args.best_model_metric]

        print(f"Best model metric: {self.args.best_model_metric}")

        self.logging_metrics = logging_metrics

    def _upload_ray_config(self, config: dict):
        if config is not None:
            print(f"Uploading ray config")
            for key, value in config.items():
                if hasattr(self.args, key):
                    setattr(self.args, key, value)
                elif hasattr(self.args.model_args, key):
                    setattr(self.args.model_args, key, value)
                else:
                    print(f"Warning: '{key}' not found in args or model_args. Ignoring.")

class TrialRunner(Runner):
    def __init__(self, args):
        super().__init__(args)

    def run_trials(self):
        result = tune.run(
            partial(super().run),
            resources_per_trial={"cpu": self.args.cpus_per_trial, "gpu": self.args.gpus_per_trial},
            config=self._get_ray_config(),
            num_samples=self.args.num_samples, # Number of times to sample from the hyperparameter space
            scheduler=self._init_ray_scheduler(),
        )

        best_trial = result.get_best_trial("loss", "min", "last")
        print(f"Best trial config: {best_trial.config}")
        print(f"Best trial final validation loss: {best_trial.last_result['loss']}")
        print(f"Best trial final validation accuracy: {best_trial.last_result['accuracy']}")

    def _init_ray_scheduler(self):
        print(f"Initializing ray scheduler: {self.args.ray_scheduler}")

        scheduler_type = self.args.ray_scheduler.upper()

        if scheduler_type == "ASHA":
            return ASHAScheduler(
                metric=self.args.ray_scheduler_metric,
                mode=self.args.ray_scheduler_mode,
                max_t=self.args.max_t,
                grace_period=self.args.ray_scheduler_grace_period,
                reduction_factor=self.args.ray_scheduler_reduction_factor,
            )

        elif scheduler_type == "FIFOSCHEDULER" or scheduler_type == "FIFO":
            return FIFOScheduler()

        elif scheduler_type == "HYPERBAND":
            return HyperBandScheduler(
                metric=self.args.ray_scheduler_metric,
                mode=self.args.ray_scheduler_mode,
                max_t=self.args.max_t
            )

        elif scheduler_type == "MEDIAN":
            return MedianStoppingRule(
                metric=self.args.ray_scheduler_metric,
                mode=self.args.ray_scheduler_mode,
                grace_period=self.args.ray_scheduler_grace_period
            )

        else:
            raise ValueError(f"Specified ray scheduler '{self.args.ray_scheduler}' is not supported.")

    def _get_ray_config(self):
        config = {
            "lr": tune.loguniform(1e-4, 1e-1),
            "weight_decay": tune.loguniform(1e-6, 1e-2),
            "batch_size": tune.choice([32, 64, 128]),
            "optimizer": tune.choice(["adam", "sgd"]),
            "momentum": tune.uniform(0.7, 0.99),
            "nesterov": tune.choice([True, False]),
            "hidden_dims": tune.choice([[32, 8], [64, 10], [128, 32]]),
            "activation": tune.choice(["relu", "tanh", "gelu"]),
        }
        return config

