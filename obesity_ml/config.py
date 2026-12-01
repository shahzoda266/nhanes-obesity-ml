"""Project-wide constants: file locations, source URLs and variable lists.

Keeping these in one place means the notebook, the Streamlit app and the
tests all use exactly the same definitions.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

# Official CDC download locations (NHANES August 2021 - August 2023, suffix "_L")
CDC_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles"
SOURCES = {
    "DEMO_L": f"{CDC_BASE}/DEMO_L.xpt",      # demographics + sample weights
    "DR1TOT_L": f"{CDC_BASE}/DR1TOT_L.xpt",  # day-1 total nutrient intakes
    "BMX_L": f"{CDC_BASE}/BMX_L.xpt",        # body measures (target only)
}

# ---------------------------------------------------------------- columns kept
DEMO_COLS = [
    "SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "DMDMARTZ",
    "DMDBORN4", "DMDHHSIZ", "INDFMPIR", "RIDEXPRG",
]
DIET_COLS = [
    "SEQN", "WTDRD1", "DR1DRSTZ", "DR1DAY", "DR1_300", "DR1TNUMF",
    "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE", "DR1TTFAT",
    "DR1TSFAT", "DR1TMFAT", "DR1TPFAT", "DR1TCHOL", "DR1TSODI", "DR1TPOTA",
    "DR1TCALC", "DR1TIRON", "DR1TVC", "DR1TCAFF", "DR1TALCO", "DR1_320Z",
    "DRQSDIET", "DRQSDT1",
]
BMX_COLS = ["SEQN", "BMXBMI", "BMXWT", "BMXHT", "BMIWT"]

# Every body-measure column is LEAKAGE: BMI = weight / height^2.
# They are kept only for checks and must never be used as model inputs.
LEAKAGE_COLS = ["BMXBMI", "BMXWT", "BMXHT", "BMIWT"]

# Reverse causation: people with obesity are more likely to be on a weight-loss
# diet *because* of their weight, so these are excluded from the features.
REVERSE_CAUSATION_COLS = ["DRQSDIET", "DRQSDT1"]

# NHANES "Refused" / "Don't know" codes that must become missing values
SPECIAL_CODES = {
    "DMDEDUC2": [7, 9],
    "DMDMARTZ": [77, 99],
    "DMDBORN4": [77, 99],
    "DR1_300": [7, 9],
}

# Energy plausibility limits (kcal/day), Willett (2013) rule
ENERGY_LIMITS = {1: (800, 4000), 2: (500, 3500)}  # RIAGENDR: 1 = male, 2 = female

# Plain water above 10 litres in one day is physiologically implausible
# (risk of water intoxication) and is treated as a recording error.
MAX_PLAIN_WATER_G = 10_000

OBESITY_BMI = 30.0
ADULT_AGE = 20

# ------------------------------------------------------------ model features
NUMERIC_FEATURES = [
    "RIDAGEYR", "INDFMPIR", "DMDHHSIZ", "DR1TNUMF",
    "log_kcal", "pct_protein", "pct_carb", "pct_fat", "pct_satfat",
    "pct_sugar", "pct_alcohol",
    "fibre_per_1000kcal", "sodium_per_1000kcal", "potassium_per_1000kcal",
    "calcium_per_1000kcal", "chol_per_1000kcal", "vitc_per_1000kcal",
    "log_caffeine", "log_water",
]
CATEGORICAL_FEATURES = [
    "RIAGENDR", "RIDRETH3", "DMDEDUC2", "DMDMARTZ", "DMDBORN4",
    "intake_vs_usual", "weekend_recall", "income_missing", "age_group",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "obese"
WEIGHT = "WTDRD1"

# Human-readable labels for the app and plots
LABELS = {
    "RIAGENDR": {1: "Male", 2: "Female"},
    "RIDRETH3": {
        1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
        4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other/Multiracial",
    },
    "DMDEDUC2": {
        1: "< 9th grade", 2: "9-11th grade", 3: "High school/GED",
        4: "Some college/AA", 5: "College graduate+",
    },
    "DMDMARTZ": {1: "Married/with partner", 2: "Widowed/divorced/separated", 3: "Never married"},
    "DMDBORN4": {1: "Born in US", 2: "Born elsewhere"},
    "intake_vs_usual": {1: "Much more than usual", 2: "Usual", 3: "Much less than usual"},
    "weekend_recall": {0: "Weekday", 1: "Weekend (Fri-Sun)"},
    "income_missing": {0: "Reported", 1: "Missing"},
}
