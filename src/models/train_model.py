from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_STATE, MODEL_PATH, METRICS_PATH
from src.features.preprocess import build_preprocessor, split_features_target, train_valid_split
from src.utils.io import save_joblib, save_json


@dataclass
class TrainingConfig:
	numeric_features: List[str]
	categorical_features: List[str]
	target_column: str
	model_type: str = "logreg"  # "rf", "xgb", "lgbm"


def create_model(model_type: str) -> object:
	if model_type == "logreg":
		return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
	if model_type == "rf":
		return RandomForestClassifier(
			n_estimators=300,
			max_depth=None,
			random_state=RANDOM_STATE,
			n_jobs=-1,
		)
	if model_type == "xgb":
		from xgboost import XGBClassifier

		return XGBClassifier(
			n_estimators=400,
			learning_rate=0.05,
			max_depth=6,
			subsample=0.8,
			colsample_bytree=0.8,
			eval_metric="logloss",
			random_state=RANDOM_STATE,
			n_jobs=-1,
		)
	if model_type == "lgbm":
		from lightgbm import LGBMClassifier

		return LGBMClassifier(
			n_estimators=600,
			learning_rate=0.05,
			max_depth=-1,
			num_leaves=31,
			subsample=0.8,
			colsample_bytree=0.8,
			random_state=RANDOM_STATE,
			n_jobs=-1,
		)
	raise ValueError(f"Unsupported model_type: {model_type}")


def train_and_evaluate(df: pd.DataFrame, cfg: TrainingConfig) -> Dict[str, float]:
	X, y = split_features_target(df, cfg.target_column)
	split = train_valid_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

	preprocessor = build_preprocessor(cfg.numeric_features, cfg.categorical_features)
	model = create_model(cfg.model_type)
	pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

	pipeline.fit(split.X_train, split.y_train)
	proba_valid = pipeline.predict_proba(split.X_valid)[:, 1]
	pred_valid = (proba_valid >= 0.5).astype(int)

	metrics = {
		"accuracy": float(accuracy_score(split.y_valid, pred_valid)),
		"f1": float(f1_score(split.y_valid, pred_valid)),
		"roc_auc": float(roc_auc_score(split.y_valid, proba_valid)),
	}

	save_joblib(MODEL_PATH, pipeline)
	save_json(METRICS_PATH, metrics)
	return metrics


