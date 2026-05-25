from __future__ import annotations

import argparse

from assert_kth.pipeline import run_pipeline
from assert_kth.utils.runtime import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the canonical ASSERT-KTH pipeline.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the experiment configuration.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(load_config(args.config))


if __name__ == "__main__":
    main()
