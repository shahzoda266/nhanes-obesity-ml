"""Automated checks for the data pipeline.

Run with:  uv run pytest
The first group uses small synthetic tables, so it runs anywhere; the second
group runs on the real NHANES files when they are present in data/raw/.
"""
import numpy as np
import pandas as pd
import pytest

from obesity_ml import config as C
from obesity_ml.data import build_cohort, implausible_energy, join_sources, replace_special_codes
from obesity_ml.features import engineer_features


def _toy_tables():
    demo = pd.DataFrame({c: [1, 2, 3] for c in C.DEMO_COLS})
    demo["SEQN"] = [1, 2, 3]
    diet = pd.DataFrame({c: [1, 2] for c in C.DIET_COLS})
    diet["SEQN"] = [1, 2]
    bmx = pd.DataFrame({c: [1, 2, 3] for c in C.BMX_COLS})
    bmx["SEQN"] = [1, 2, 3]
    return demo, diet, bmx


# ----------------------------------------------------------- synthetic tests
def test_join_keeps_only_participants_in_all_files():
    demo, diet, bmx = _toy_tables()
    merged = join_sources(demo, diet, bmx)
    assert sorted(merged["SEQN"]) == [1, 2]


def test_join_rejects_duplicate_ids():
    demo, diet, bmx = _toy_tables()
    diet = pd.concat([diet, diet.iloc[[0]]])  # participant 1 twice
    with pytest.raises(pd.errors.MergeError):
        join_sources(demo, diet, bmx)


def test_special_codes_become_missing():
    df = pd.DataFrame({"DMDEDUC2": [1, 7, 9], "DMDMARTZ": [1, 77, 99],
                       "DMDBORN4": [1, 2, 99], "DR1_300": [1, 7, 3]})
    out = replace_special_codes(df)
    assert out["DMDEDUC2"].isna().sum() == 2
    assert out["DMDMARTZ"].isna().sum() == 2
    assert out["DMDBORN4"].isna().sum() == 1
    assert out["DR1_300"].isna().sum() == 1


def test_energy_limits_are_sex_specific():
    df = pd.DataFrame({"RIAGENDR": [1, 1, 2, 2], "DR1TKCAL": [700, 3800, 450, 3800]})
    assert implausible_energy(df).tolist() == [True, False, True, True]


def test_macronutrient_percentages_add_up():
    df = pd.DataFrame({
        "DR1TKCAL": [2000.0], "DR1TPROT": [75.0], "DR1TCARB": [250.0], "DR1TTFAT": [70.0],
        "DR1TSFAT": [20.0], "DR1TSUGR": [90.0], "DR1TALCO": [10.0], "DR1TFIBE": [20.0],
        "DR1TSODI": [3000.0], "DR1TPOTA": [2500.0], "DR1TCALC": [900.0], "DR1TCHOL": [250.0],
        "DR1TVC": [60.0], "DR1TCAFF": [100.0], "DR1_320Z": [1000.0], "DR1DAY": [7],
        "DR1_300": [1], "INDFMPIR": [np.nan], "RIDAGEYR": [45],
    })
    out = engineer_features(df).iloc[0]
    assert out["pct_protein"] == pytest.approx(15.0)
    assert out["pct_carb"] == pytest.approx(50.0)
    assert out["fibre_per_1000kcal"] == pytest.approx(10.0)
    assert out["weekend_recall"] == 1
    assert out["income_missing"] == 1
    assert out["age_group"] == "40-59"


def test_no_leakage_or_reverse_causation_in_features():
    forbidden = set(C.LEAKAGE_COLS) | set(C.REVERSE_CAUSATION_COLS) | {C.TARGET}
    assert not forbidden & set(C.FEATURES)
    assert not any(f.startswith("BMX") for f in C.FEATURES)


# --------------------------------------------------------- real-data tests
HAVE_DATA = all((C.RAW_DIR / f"{n}.xpt").exists() for n in C.SOURCES)


@pytest.fixture(scope="module")
def cohort():
    from obesity_ml.data import load_sources
    src = load_sources()
    merged = join_sources(src["DEMO_L"], src["DR1TOT_L"], src["BMX_L"])
    return build_cohort(merged)


@pytest.mark.skipif(not HAVE_DATA, reason="NHANES .xpt files not in data/raw/")
def test_cohort_inclusion_criteria(cohort):
    df, funnel = cohort
    assert df["RIDAGEYR"].min() >= C.ADULT_AGE
    assert (df["RIDEXPRG"] != 1).all()
    assert (df["DR1DRSTZ"] == 1).all()
    assert df["BMXBMI"].notna().all()
    assert not implausible_energy(df).any()
    assert df["SEQN"].is_unique
    assert funnel["rows"].is_monotonic_decreasing


@pytest.mark.skipif(not HAVE_DATA, reason="NHANES .xpt files not in data/raw/")
def test_target_matches_bmi_definition(cohort):
    df, _ = cohort
    assert ((df["BMXBMI"] >= 30) == (df["obese"] == 1)).all()
    assert 0.3 < df["obese"].mean() < 0.5  # national prevalence is ~40%


PROCESSED = C.PROCESSED_DIR / "nhanes_obesity_adults.csv"


@pytest.mark.skipif(not (HAVE_DATA and PROCESSED.exists()), reason="run the notebook first")
def test_package_reproduces_notebook_dataset(cohort):
    """The app's shared code must build exactly the dataset the notebook built."""
    df, _ = cohort
    nb = pd.read_csv(PROCESSED)
    assert set(df["SEQN"]) == set(nb["SEQN"])
    pkg = engineer_features(df).set_index("SEQN").loc[nb["SEQN"]]
    for col in C.NUMERIC_FEATURES:
        np.testing.assert_allclose(pkg[col].to_numpy(float), nb[col].to_numpy(float), rtol=1e-6, equal_nan=True)
    for col in C.CATEGORICAL_FEATURES:
        a = pkg[col].astype(str).fillna("missing").to_numpy()
        b = nb[col].astype(str).fillna("missing").to_numpy()
        assert (a == b).all(), col


@pytest.mark.skipif(not (C.MODELS_DIR / "final_model.joblib").exists(), reason="run the notebook first")
def test_saved_final_model_scores_test_split():
    import joblib
    from sklearn.metrics import roc_auc_score

    nb = pd.read_csv(PROCESSED)
    test = nb[nb["split"] == "test"]
    proba = joblib.load(C.MODELS_DIR / "final_model.joblib").predict_proba(test[C.FEATURES])[:, 1]
    assert ((proba > 0) & (proba < 1)).all()
    assert 0.55 < roc_auc_score(test["obese"], proba) < 0.75
