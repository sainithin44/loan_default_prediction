from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class SplitData:
	X_train: pd.DataFrame
	X_valid: pd.DataFrame
	y_train: pd.Series
	y_valid: pd.Series


def build_preprocessor(
	numeric_features: List[str], categorical_features: List[str]
) -> ColumnTransformer:
	numeric_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler(with_mean=False)),
		]
	)

	categorical_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			(
				"encoder",
				OneHotEncoder(handle_unknown="ignore", sparse_output=True),
			),
		]
	)

	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_pipeline, numeric_features),
			("cat", categorical_pipeline, categorical_features),
		]
	)
	return preprocessor


def split_features_target(
	data: pd.DataFrame, target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
	X = data.drop(columns=[target_column])
	y = data[target_column]
	return X, y


def train_valid_split(
	X: pd.DataFrame,
	y: pd.Series,
	test_size: float = 0.2,
	random_state: int = 42,
) -> SplitData:
	X_train, X_valid, y_train, y_valid = train_test_split(
		X, y, test_size=test_size, stratify=y, random_state=random_state
	)
	return SplitData(X_train, X_valid, y_train, y_valid)




