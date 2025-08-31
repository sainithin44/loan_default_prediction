import json
from pathlib import Path
from typing import Any

import joblib


def ensure_parent_dir(path: Path) -> None:
	"""Create parent directory for a file path if it doesn't exist."""
	path.parent.mkdir(parents=True, exist_ok=True)


def save_json(path: str | Path, data: dict[str, Any]) -> None:
	path_obj = Path(path)
	ensure_parent_dir(path_obj)
	with path_obj.open("w", encoding="utf-8") as f:
		json.dump(data, f, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
	with Path(path).open("r", encoding="utf-8") as f:
		return json.load(f)


def save_joblib(path: str | Path, obj: Any) -> None:
	path_obj = Path(path)
	ensure_parent_dir(path_obj)
	joblib.dump(obj, path_obj)


def load_joblib(path: str | Path) -> Any:
	return joblib.load(Path(path))




