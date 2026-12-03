"""Shared loaders, labels and styling for every page of the app."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from obesity_ml import config as C  # noqa: E402

STUDENT_ID = "00018590"

# Colour-blind-checked categorical palette (fixed order) + neutrals
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
CLASS_COLORS = {"Not obese": BLUE, "Obese": ORANGE}
MODEL_COLORS = {"Logistic Regression": BLUE, "K-Nearest Neighbours": ORANGE,
                "Random Forest": AQUA, "Gradient Boosting": YELLOW}
MODEL_FILES = {"Logistic Regression": "logistic_regression", "K-Nearest Neighbours": "k_nearest_neighbours",
               "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting"}

pio.templates["cw"] = go.layout.Template(layout=dict(
    font=dict(family="Arial, sans-serif", size=13, color="#191919"),
    colorway=[BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17"],
    xaxis=dict(gridcolor="#ececec", zeroline=False, linecolor="#9c9c9c"),
    yaxis=dict(gridcolor="#ececec", zeroline=False, linecolor="#9c9c9c"),
    margin=dict(l=10, r=10, t=50, b=10), hoverlabel=dict(font_size=12),
    legend=dict(bgcolor="rgba(0,0,0,0)", itemclick=False, itemdoubleclick=False),  # legends are labels, not toggles
    shapedefaults=dict(opacity=1, line=dict(width=2)),  # simple_white hides reference lines (width 0, 30% opacity)
))
pio.templates.default = "simple_white+cw"

# Hide Plotly's hover toolbar (zoom/autoscale/PNG icons): it overlaps titles and confuses readers.
PLOT_CONFIG = {"displayModeBar": False}

LABELS = {
    "RIAGENDR": {1: "Male", 2: "Female"},
    "RIDRETH3": {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black",
                 6: "NH Asian", 7: "Other/Multiracial"},
    "DMDEDUC2": {1: "< 9th grade", 2: "9-11th grade", 3: "High school/GED", 4: "Some college/AA",
                 5: "College graduate+"},
    "DMDMARTZ": {1: "Married/with partner", 2: "Widowed/divorced/separated", 3: "Never married"},
    "DMDBORN4": {1: "Born in US", 2: "Born elsewhere"},
    "DR1_300": {1: "Much more than usual", 2: "Usual", 3: "Much less than usual"},
}

NUTRIENTS = {
    "DR1TKCAL": "Energy (kcal)", "DR1TPROT": "Protein (g)", "DR1TCARB": "Carbohydrate (g)",
    "DR1TSUGR": "Total sugars (g)", "DR1TFIBE": "Fibre (g)", "DR1TTFAT": "Total fat (g)",
    "DR1TSFAT": "Saturated fat (g)", "DR1TCHOL": "Cholesterol (mg)", "DR1TSODI": "Sodium (mg)",
    "DR1TPOTA": "Potassium (mg)", "DR1TCALC": "Calcium (mg)", "DR1TVC": "Vitamin C (mg)",
    "DR1TCAFF": "Caffeine (mg)", "DR1TALCO": "Alcohol (g)", "DR1_320Z": "Plain water (g)",
    "DR1TNUMF": "Foods reported (n)",
}
ENGINEERED = {
    "pct_protein": "% energy from protein", "pct_carb": "% energy from carbohydrate",
    "pct_fat": "% energy from fat", "pct_satfat": "% energy from saturated fat",
    "pct_sugar": "% energy from sugar", "pct_alcohol": "% energy from alcohol",
    "fibre_per_1000kcal": "Fibre per 1,000 kcal", "sodium_per_1000kcal": "Sodium per 1,000 kcal",
    "potassium_per_1000kcal": "Potassium per 1,000 kcal", "calcium_per_1000kcal": "Calcium per 1,000 kcal",
    "chol_per_1000kcal": "Cholesterol per 1,000 kcal", "vitc_per_1000kcal": "Vitamin C per 1,000 kcal",
    "log_kcal": "Energy (log kcal)", "log_caffeine": "Caffeine (log)", "log_water": "Plain water (log)",
}
OTHER = {"RIDAGEYR": "Age (years)", "INDFMPIR": "Income-to-poverty ratio", "DMDHHSIZ": "Household size",
         "BMXBMI": "BMI (kg/m²)"}
ALL_NAMES = {**NUTRIENTS, **ENGINEERED, **OTHER}


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "nhanes_obesity_adults.csv")
    df["Obesity status"] = df["obese"].map({0: "Not obese", 1: "Obese"})
    df["Sex"] = df["RIAGENDR"].map(LABELS["RIAGENDR"])
    df["Ethnicity"] = df["RIDRETH3"].map(LABELS["RIDRETH3"])
    df["Education"] = df["DMDEDUC2"].map(LABELS["DMDEDUC2"])
    df["Age group"] = df["age_group"]
    df["Income group"] = pd.cut(df["INDFMPIR"], [-0.01, 1.3, 3.5, 5.01], labels=["< 1.3", "1.3-3.5", "> 3.5"]).astype(str)
    df.loc[df["INDFMPIR"].isna(), "Income group"] = "Missing"
    df["Intake vs usual"] = df["DR1_300"].map(LABELS["DR1_300"])
    return df


@st.cache_data
def load_result(name: str, index: bool = False) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name, index_col=0 if index else None)


@st.cache_data
def load_meta() -> dict:
    return json.loads((ROOT / "results" / "final_model.json").read_text())


@st.cache_resource
def load_model(file_stem: str):
    return joblib.load(ROOT / "models" / f"{file_stem}.joblib")


def weighted_rate(df: pd.DataFrame) -> float:
    return float(np.average(df["obese"], weights=df["WTDRD1"])) if len(df) else float("nan")


def footer():
    st.divider()
    st.caption(f"Student ID {STUDENT_ID} · 6COSC017C-n Machine Learning and Data Analytics · "
               "Data: CDC/NCHS NHANES August 2021–August 2023 (public use). "
               "Educational project, not a medical tool.")
