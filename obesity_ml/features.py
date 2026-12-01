"""Feature engineering.

Almost every nutrient rises with total calories, so raw grams mostly measure
"how much food was reported". Expressing nutrients as a share of energy or per
1,000 kcal (the nutrient density method) separates diet *quality/composition*
from diet *quantity*, and removes most of the collinearity between them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KCAL_PER_GRAM = {"protein": 4, "carb": 4, "fat": 9, "alcohol": 7}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    kcal = out["DR1TKCAL"].clip(lower=1)  # guard against division by zero

    # Composition: % of energy from each macronutrient
    out["pct_protein"] = 100 * KCAL_PER_GRAM["protein"] * out["DR1TPROT"] / kcal
    out["pct_carb"] = 100 * KCAL_PER_GRAM["carb"] * out["DR1TCARB"] / kcal
    out["pct_fat"] = 100 * KCAL_PER_GRAM["fat"] * out["DR1TTFAT"] / kcal
    out["pct_satfat"] = 100 * KCAL_PER_GRAM["fat"] * out["DR1TSFAT"] / kcal
    out["pct_sugar"] = 100 * KCAL_PER_GRAM["carb"] * out["DR1TSUGR"] / kcal
    out["pct_alcohol"] = 100 * KCAL_PER_GRAM["alcohol"] * out["DR1TALCO"] / kcal

    # Density: amount per 1,000 kcal
    per_1000 = 1000 / kcal
    out["fibre_per_1000kcal"] = out["DR1TFIBE"] * per_1000
    out["sodium_per_1000kcal"] = out["DR1TSODI"] * per_1000
    out["potassium_per_1000kcal"] = out["DR1TPOTA"] * per_1000
    out["calcium_per_1000kcal"] = out["DR1TCALC"] * per_1000
    out["chol_per_1000kcal"] = out["DR1TCHOL"] * per_1000
    out["vitc_per_1000kcal"] = out["DR1TVC"] * per_1000

    # Right-skewed quantities: log1p compresses the long tail
    out["log_kcal"] = np.log1p(out["DR1TKCAL"])
    out["log_caffeine"] = np.log1p(out["DR1TCAFF"])
    out["log_water"] = np.log1p(out["DR1_320Z"])

    # Context of the recall
    out["weekend_recall"] = out["DR1DAY"].isin([1, 6, 7]).astype(int)  # Sun, Fri, Sat
    out["intake_vs_usual"] = out["DR1_300"]
    out["income_missing"] = out["INDFMPIR"].isna().astype(int)
    # age group lets a linear model capture the inverted-U age pattern
    out["age_group"] = age_band(out["RIDAGEYR"]).astype(str)
    return out


def age_band(age: pd.Series) -> pd.Series:
    """Age bands used by NCHS obesity reports (for EDA / subgroup analysis)."""
    return pd.cut(age, bins=[19, 39, 59, 120], labels=["20-39", "40-59", "60+"])
