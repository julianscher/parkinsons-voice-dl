from src.plotter import Plotter
from pathlib import Path


def main() -> None:
    logs_path = Path("results/logs")
    out_plots_path = Path("results/plots")

    plotter = Plotter(logs_path, out_plots_path)
    plotter.create_plots([("train_loss", True), ("valid_loss", True), ("train_mae", True),
                          ("valid_mae", True), ("train_r2_score", True), ("valid_r2_score", True)],
                         ["test_loss", "test_mae", "test_r2_score"])


if __name__ == "__main__":
    main()
