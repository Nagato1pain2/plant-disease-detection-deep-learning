from __future__ import annotations

import argparse
from pathlib import Path

from image_classifier_pipeline import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    run_training_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the plant-disease image classifier."
    )
    parser.add_argument("--train-dir", required=True, help="Path to the training directory.")
    parser.add_argument("--valid-dir", help="Optional path to the validation directory.")
    parser.add_argument("--test-dir", help="Optional path to a labeled test directory.")
    parser.add_argument(
        "--unlabeled-test-dir",
        help="Optional path to an unlabeled image directory for sample predictions.",
    )
    parser.add_argument("--output-dir", default="artifacts", help="Directory for generated artifacts.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-datasets", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    _, labels, evaluation = run_training_pipeline(
        train_dir=args.train_dir,
        valid_dir=args.valid_dir,
        test_dir=args.test_dir,
        unlabeled_test_dir=args.unlabeled_test_dir,
        output_dir=Path(args.output_dir),
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        cache_datasets=args.cache_datasets,
    )

    print(f"Classes: {len(labels)}")
    print("Validation metrics:", evaluation["validation"]["metrics"])
    print(f"Artifacts saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
