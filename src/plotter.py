import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


class Plotter:
    """
    Handles plotting of training metrics and losses.
    """

    def __init__(self, experiments_root, plot_root):
        self.experiments_root = Path(experiments_root)
        self.plot_root = Path(plot_root)
        self.plot_root.mkdir(parents=True, exist_ok=True)

    def _load_metrics(self, metrics_path):
        if not metrics_path.exists():
            raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
        with open(metrics_path, "r") as f:
            return json.load(f)

    def collect_metric_by_model(self, metric_name):
        """
        Collects for a given metric (e.g. 'train_loss', 'accuracy', 'f1', etc.)
        all values for each model and all seeds.
        Returns two dicts: model_metrics, model_epochs
        """
        model_metrics = {}
        model_epochs = {}

        for exp_dir in self.experiments_root.iterdir():
            if exp_dir.is_dir():
                metrics_path = exp_dir / "log.json"
                if not metrics_path.exists():
                    metrics_path = exp_dir / "metrics.json"
                if metrics_path.exists():
                    metrics = self._load_metrics(metrics_path)
                    config = metrics.get("config", {})
                    model_name = config.get("name", "unknown_model")
                    train_entries = metrics.get("train", [])
                    train_entries = sorted(train_entries, key=lambda x: x["epoch"])
                    values = [entry.get(metric_name) for entry in train_entries]
                    epochs = [entry["epoch"] for entry in train_entries]
                    if values and any(v is not None for v in values):
                        model_metrics.setdefault(model_name, []).append(values)
                        model_epochs.setdefault(model_name, []).append(epochs)

        return model_metrics, model_epochs

    def plot_model_by_train_metric(self, metric_name, use_bootstrap_ci=False, ci=0.95, n_bootstrap=1000):
        """
        Plots a given metric for all models.
        If use_bootstrap_ci=True, plots bootstrap confidence intervals instead of std.
        """

        model_metrics, model_epochs = self.collect_metric_by_model(metric_name)
        colors = sns.color_palette("tab10")
        plt.figure(figsize=(8, 6))

        for idx, (model_name, values_list) in enumerate(model_metrics.items()):
            values_arr = np.array(values_list, dtype=np.float32)
            epochs = np.array(model_epochs[model_name][0])
            mean_values = np.nanmean(values_arr, axis=0)
            color = colors[idx % len(colors)]

            if use_bootstrap_ci:
                lower, upper = [], []
                for i in range(values_arr.shape[1]):
                    data = values_arr[:, i]
                    data = data[~np.isnan(data)]
                    if len(data) == 0:
                        lower.append(np.nan)
                        upper.append(np.nan)
                        continue
                    boot_means = []
                    for _ in range(n_bootstrap):
                        sample = np.random.choice(data, size=len(data), replace=True)
                        boot_means.append(np.mean(sample))
                    alpha = 1 - ci
                    lower.append(np.percentile(boot_means, 100 * alpha / 2))
                    upper.append(np.percentile(boot_means, 100 * (1 - alpha / 2)))
                lower = np.array(lower)
                upper = np.array(upper)
                plt.plot(epochs, mean_values, label=f'{model_name} (mean)', color=color)
                plt.fill_between(epochs, lower, upper, color=color, alpha=0.2, label=f'{model_name} ({int(ci*100)}% CI)')
            else:
                std_values = np.nanstd(values_arr, axis=0)
                plt.plot(epochs, mean_values, label=f'{model_name} (mean)', color=color)
                plt.fill_between(epochs, mean_values - std_values, mean_values + std_values, color=color, alpha=0.2, label=f'{model_name} (std)')

        if not model_metrics:
            print(f"No train data found for metric '{metric_name}'.")
            return

        suffix = "_bootstrap_CI" if use_bootstrap_ci else ""
        suffix_title = " (with bootstrap)" if use_bootstrap_ci else ""
        plt.xlim(np.min(epochs), np.max(epochs))
        plt.xlabel("Epoch")
        if any([metric in metric_name for metric in ["accuracy", "precision", "recall", "f1", "roc_auc_score"]]):
            plt.ylim(0.0, 1.1)
        if "r2_score" in metric_name:
            plt.ylim(top=1.1)
        plt.ylabel(metric_name.replace('valid', '').replace('train', '').replace("_", " ").title())
        plt.title(metric_name.replace('valid', 'Validation').replace('train', 'Training').replace("_", " ").title() + suffix_title)
        plt.legend(loc=("upper right" if "loss" in metric_name else "lower right"))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.plot_root / (metric_name + suffix + ".pdf"))
        plt.show()

    def plot_model_by_test_metric(self, metric_name):
        """
        Creates a boxplot for a test metric:
        Each box represents a model, the values are the seeds.
        """
        model_metrics = {}

        for exp_dir in self.experiments_root.iterdir():
            if exp_dir.is_dir():
                metrics_path = exp_dir / "log.json"
                if not metrics_path.exists():
                    metrics_path = exp_dir / "metrics.json"
                if metrics_path.exists():
                    metrics = self._load_metrics(metrics_path)
                    config = metrics.get("config", {})
                    model_name = config.get("name", "unknown_model")
                    test_metrics = metrics.get("test", {})
                    value = test_metrics.get(metric_name)

                    if value is not None:
                        model_metrics.setdefault(model_name, []).append(value)

        if not model_metrics:
            print(f"No test data found for metric '{metric_name}'.")
            return

        plt.figure(figsize=(8, 6))
        # keep label order stable and readable
        models = sorted(model_metrics.keys())
        data = [model_metrics[m] for m in models]
        plt.boxplot(data, labels=models)
        plt.ylabel(metric_name.replace("_", " ").title())
        plt.title(metric_name.replace("test", "Test").replace('_', " ").title() + " (Boxplot over Seeds)")
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig(self.plot_root / (metric_name + "_boxplot.pdf"))
        plt.show()

    def create_plots(self, train_metrics, test_metrics):
        """
        Create all plots.
        """

        fontsize = 14

        plt.rcParams.update({
            'font.size': fontsize,
            'axes.titlesize': fontsize,
            'axes.labelsize': fontsize,
            'xtick.labelsize': fontsize - 2,
            'ytick.labelsize': fontsize - 2,
            'legend.fontsize': fontsize
        })

        for metric, flag in train_metrics:
            self.plot_model_by_train_metric(metric, flag)
        for metric in test_metrics:
            self.plot_model_by_test_metric(metric)
        print("Plots created and saved to results/plots.")
