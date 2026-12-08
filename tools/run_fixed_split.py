from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--log_path", type=Path, required=True)
    wrapper_args, original_args = parser.parse_known_args()

    spec = importlib.util.spec_from_file_location(
        "original_multiscale", wrapper_args.source.resolve()
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load original script: {wrapper_args.source}")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)

    original_split = original.split_train_val_indices

    def fixed_split_train_val_indices(samples, val_ratio: float, seed: int):
        return original_split(samples, val_ratio, wrapper_args.split_seed)

    original.split_train_val_indices = fixed_split_train_val_indices
    wrapper_args.log_path.parent.mkdir(parents=True, exist_ok=True)
    with wrapper_args.log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            print(
                f"Fixed validation split seed: {wrapper_args.split_seed}; "
                "training seed is recorded by the original script arguments."
            )
            sys.argv = [str(wrapper_args.source), *original_args]
            original.main()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
