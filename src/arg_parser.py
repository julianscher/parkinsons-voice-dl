from argparse import ArgumentParser, Namespace

from src.utils import str_to_bool


class ArgParser(ArgumentParser):
    """
    Argument parser.
    """
    def __init__(self) -> None:
        super().__init__()
        self.add_argument('--config', type=str, default="mlp_baseline.yml", required=False)
        self.add_argument('--log_dir', type=str, default="results/logs", required=False)

        self.add_argument('--seed', type=int, required=False, default=0)
        self.add_argument('--slurm', type=str_to_bool, required=False, default=False)

    def parse(self) -> Namespace:
        """
        Parses command-line arguments.

        Returns:
            Namespace: Parsed arguments.
        """
        return self.parse_args()
