from src.arg_parser import ArgParser
from src.runner import Runner, TrialRunner
from src.utils import load_config


def main() -> None:
    parser = ArgParser()
    args = parser.parse_args()
    args = load_config(args, parser)

    if args.use_ray:
        runner = TrialRunner(args=args)
        runner.run_trials()
    else:
        runner = Runner(args=args)
        runner.run()


if __name__ == "__main__":
    main()
