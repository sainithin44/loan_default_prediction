import os
import sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
	sys.path.insert(0, str(_ROOT))
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from src.utils.io import load_joblib
from src.config import MODEL_PATH


st.set_page_config(page_title="Loan Default Predictor", page_icon="💸", layout="centered")
st.title("Loan Default Predictor")


@st.cache_resource
def load_model():
	return load_joblib(MODEL_PATH)


with st.sidebar:
	st.header("About")
	st.write("Upload a CSV with applicant rows (no target column) to get default probabilities.")


uploaded = st.file_uploader("Upload CSV for prediction", type=["csv"]) 

if uploaded is not None:
	df = pd.read_csv(uploaded)
	model = load_model()
	proba = model.predict_proba(df)[:, 1]
	result = df.copy()
	result["default_probability"] = proba
	st.subheader("Predictions")
	st.dataframe(result.head(50))
	st.download_button(
		label="Download predictions CSV",
		data=result.to_csv(index=False).encode("utf-8"),
		file_name="predictions.csv",
		mime="text/csv",
	)
else:
	st.info("Awaiting CSV upload...")




