import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic(n_samples: int, random_state: int = 42) -> pd.DataFrame:
	rng = np.random.default_rng(random_state)

	income = rng.normal(60000, 20000, size=n_samples).clip(10000, 200000)
	loan_amount = rng.normal(15000, 7000, size=n_samples).clip(1000, 100000)
	interest_rate = rng.normal(12, 4, size=n_samples).clip(5, 35)
	loan_term = rng.integers(6, 84, size=n_samples)
	age = rng.integers(21, 68, size=n_samples)
	employment_length_years = rng.integers(0, 40, size=n_samples)
	dependents = rng.integers(0, 5, size=n_samples)
	credit_history = rng.choice(["good", "average", "poor"], size=n_samples, p=[0.6, 0.3, 0.1])
	marital_status = rng.choice(["single", "married", "divorced"], size=n_samples, p=[0.4, 0.5, 0.1])
	education = rng.choice(["high_school", "bachelors", "masters"], size=n_samples, p=[0.4, 0.4, 0.2])
	property_area = rng.choice(["urban", "semiurban", "rural"], size=n_samples, p=[0.5, 0.3, 0.2])

	# Derived features
	dti_ratio = (loan_amount * (interest_rate / 100.0)) / (income / 12.0)
	existing_loan_count = rng.integers(0, 6, size=n_samples)

	# Default probability influenced by risk factors
	logit = (
		-3.0
		+ 0.00003 * loan_amount
		+ 0.07 * interest_rate
		+ 0.02 * (dti_ratio * 100)
		+ 0.1 * existing_loan_count
		- 0.00001 * income
		- 0.01 * employment_length_years
	)
	logit += np.where(credit_history == "poor", 1.0, 0.0)
	logit += np.where(credit_history == "average", 0.4, 0.0)
	logit += np.where(property_area == "rural", 0.2, 0.0)
	prob_default = 1 / (1 + np.exp(-logit))
	default = (rng.random(size=n_samples) < prob_default).astype(int)

	df = pd.DataFrame(
		{
			"income": income,
			"loan_amount": loan_amount,
			"interest_rate": interest_rate,
			"loan_term": loan_term,
			"age": age,
			"employment_length_years": employment_length_years,
			"dependents": dependents,
			"credit_history": credit_history,
			"marital_status": marital_status,
			"education": education,
			"property_area": property_area,
			"dti_ratio": dti_ratio,
			"existing_loan_count": existing_loan_count,
			"default": default,
		}
	)
	return df


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--out", default="data/loan_train.csv")
	parser.add_argument("--n", type=int, default=3000)
	args = parser.parse_args()

	df = make_synthetic(args.n)
	out_path = Path(args.out)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(out_path, index=False)
	print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
	main()


