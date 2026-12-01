"""Entry point: multi-page navigation for the NHANES obesity ML app.

Run locally with:  uv run streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for path in (APP_DIR, APP_DIR.parent):  # make common.py and the obesity_ml package importable
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

st.set_page_config(page_title="Obesity from diet - NHANES ML", page_icon="🥗", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/explorer.py", title="Data explorer", icon=":material/dashboard:"),
    st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
    st.Page("views/train.py", title="Train a model", icon=":material/model_training:"),
    st.Page("views/evaluate.py", title="Evaluation", icon=":material/analytics:"),
    st.Page("views/predict.py", title="Predict", icon=":material/person_search:"),
]
st.navigation(pages).run()
