import os
import sys
sys.path.insert(0, os.path.abspath('.'))
import argparse
from pathlib import Path

import pandas as pd

from src.config import RANDOM_STATE
from src.models.train_model import TrainingConfig, train_and_evaluate


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train loan default model")
	parser.add_argument("--data", required=False, default="data/loan_train.csv", help="Path to CSV data")
	parser.add_argument("--target", required=False, default="default", help="Target column name")
	parser.add_argument(
		"--model_type",
		required=False,
		choices=["logreg", "rf", "xgb", "lgbm"],
		default="logreg",
		help="Model type",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	df = pd.read_csv(args.data)

	# Heuristic feature type separation
	numeric_features = df.select_dtypes(include=["number"]).columns.tolist()
	if args.target in numeric_features:
		numeric_features.remove(args.target)
	categorical_features = [c for c in df.columns if c not in numeric_features + [args.target]]

	cfg = TrainingConfig(
		numeric_features=numeric_features,
		categorical_features=categorical_features,
		target_column=args.target,
		model_type=args.model_type,
	)

	metrics = train_and_evaluate(df, cfg)
	print("Training complete. Metrics:")
	for k, v in metrics.items():
		print(f"- {k}: {v:.4f}")


if __name__ == "__main__":
	main()


