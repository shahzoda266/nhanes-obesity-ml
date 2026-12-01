"""Loading, joining and cleaning the three NHANES source files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def load_xpt(name: str, raw_dir=C.RAW_DIR) -> pd.DataFrame:
    """Read one SAS transport (.xpt) file; download it from CDC if absent."""
    path = raw_dir / f"{name}.xpt"
    if not path.exists():
        import urllib.request

        raw_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(C.SOURCES[name], path)
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    df["SEQN"] = df["SEQN"].astype("int64")
    # pandas decodes SAS-transport zeros as 5.4e-79; restore them to exact 0
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df


def load_sources(raw_dir=C.RAW_DIR) -> dict[str, pd.DataFrame]:
    return {name: load_xpt(name, raw_dir) for name in C.SOURCES}


def join_sources(demo: pd.DataFrame, diet: pd.DataFrame, bmx: pd.DataFrame) -> pd.DataFrame:
    """Inner-join the three files on SEQN.

    validate="one_to_one" makes pandas raise an error if any participant
    appears twice in either table, so a silent row explosion is impossible.
    """
    merged = (
        demo[C.DEMO_COLS]
        .merge(diet[C.DIET_COLS], on="SEQN", how="inner", validate="one_to_one")
        .merge(bmx[C.BMX_COLS], on="SEQN", how="inner", validate="one_to_one")
    )
    return merged


def replace_special_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Turn 'Refused'/'Don't know' codes (7, 9, 77, 99) into NaN."""
    out = df.copy()
    for col, codes in C.SPECIAL_CODES.items():
        out[col] = out[col].where(~out[col].isin(codes), np.nan)
    return out


def correct_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Value-level corrections (rows are kept, bad values become NaN)."""
    out = replace_special_codes(df)
    out["DR1_320Z"] = out["DR1_320Z"].where(out["DR1_320Z"] <= C.MAX_PLAIN_WATER_G, np.nan)
    return out


def implausible_energy(df: pd.DataFrame) -> pd.Series:
    """True where reported energy is outside Willett's sex-specific range."""
    low = df["RIAGENDR"].map({k: v[0] for k, v in C.ENERGY_LIMITS.items()})
    high = df["RIAGENDR"].map({k: v[1] for k, v in C.ENERGY_LIMITS.items()})
    return (df["DR1TKCAL"] < low) | (df["DR1TKCAL"] > high)


def build_cohort(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the inclusion criteria one at a time and record a funnel.

    Returns the analytic cohort and a table of how many rows each step removed.
    """
    steps = [("Joined DEMO + DR1TOT + BMX", merged)]
    df = merged[merged["RIDAGEYR"] >= C.ADULT_AGE]
    steps.append(("Adults aged 20+", df))
    df = df[df["RIDEXPRG"] != 1]
    steps.append(("Not pregnant", df))
    df = df[df["DR1DRSTZ"] == 1]
    steps.append(("Reliable dietary recall (DR1DRSTZ = 1)", df))
    df = df[df["BMXBMI"].notna()]
    steps.append(("BMI measured", df))
    df = df[~implausible_energy(df)]
    steps.append(("Plausible energy intake (Willett)", df))

    funnel = pd.DataFrame(
        {"step": [s for s, _ in steps], "rows": [len(d) for _, d in steps]}
    )
    funnel["removed"] = (-funnel["rows"].diff()).fillna(0).astype(int)

    df = correct_errors(df)
    df = df.assign(obese=(df["BMXBMI"] >= C.OBESITY_BMI).astype(int))
    return df.reset_index(drop=True), funnel
