import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from common import PLOT_CONFIG, BLUE, ENGINEERED, GREY, NUTRIENTS, ORANGE, footer, load_data, load_result

from obesity_ml import config as C

df = load_data()
st.title("Preprocessing")
st.caption("Every cleaning and transformation step, with interactive demonstrations of the choices made.")

tab_flow, tab_errors, tab_fe, tab_missing, tab_scale, tab_split = st.tabs(
    ["1 · Participant flow", "2 · Error correction", "3 · Feature engineering", "4 · Missing values",
     "5 · Encoding & scaling", "6 · Leakage & split"])

# ------------------------------------------------------------------ 1. flow
with tab_flow:
    flow = load_result("participant_flow.csv")
    fig = go.Figure(go.Bar(y=flow["step"][::-1], x=flow["rows"][::-1], orientation="h", marker_color=BLUE,
                           text=[f"{r:,} people" + (f"  ·  {d:,} removed" if d else "") for r, d in zip(flow["rows"][::-1], flow["removed"][::-1])],
                           textposition="outside", hovertemplate="%{y}: %{x:,} participants<extra></extra>"))
    fig.update_layout(title="How 8,860 people became 4,446",
                      xaxis_title="People remaining", xaxis_range=[0, flow["rows"].max() * 1.45], height=380)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.caption("Each bar = people left after that rule. \"Removed\" = how many that rule took out.")
    st.markdown(
        """
| Step | Why |
|---|---|
| **Inner join on SEQN** (validated one-to-one) | A participant is only usable with predictors *and* target. The 3,073 people missing from the exam files were interviewed but never examined. |
| **Adults 20+** | The BMI ≥ 30 definition is for adults; children use age- and sex-specific percentiles. |
| **Not pregnant** | Pregnancy raises weight for reasons unrelated to obesity. |
| **Reliable recall** (`DR1DRSTZ = 1`) | CDC flags incomplete or low-quality recalls. |
| **BMI measured** | The target cannot be missing. |
| **Plausible energy** (Willett's rule) | < 500 / > 3,500 kcal (women) or < 800 / > 4,000 kcal (men) is not a credible full day of eating. |
"""
    )

# ------------------------------------------------------------------ 2. errors
with tab_errors:
    st.markdown("**Try the energy plausibility rule.** Move the limits and see how many recalls are excluded and how "
                "the cohort changes. *(The cohort shown here has already passed the default rule, so only tightening has an effect.)*")
    c1, c2 = st.columns(2)
    women = c1.slider("Women: plausible range (kcal)", 0, 6000, C.ENERGY_LIMITS[2], step=100)
    men = c2.slider("Men: plausible range (kcal)", 0, 6000, C.ENERGY_LIMITS[1], step=100)
    low = df["RIAGENDR"].map({1: men[0], 2: women[0]})
    high = df["RIAGENDR"].map({1: men[1], 2: women[1]})
    keep = df["DR1TKCAL"].between(low, high)
    m1, m2, m3 = st.columns(3)
    m1.metric("Recalls kept", f"{keep.sum():,}", f"{keep.sum() - len(df):,}", delta_color="off")
    m2.metric("Obesity rate among kept", f"{df.loc[keep, 'obese'].mean():.1%}")
    m3.metric("Obesity rate among excluded", f"{df.loc[~keep, 'obese'].mean():.1%}" if (~keep).any() else "–")
    fig = px.histogram(df.assign(kept=np.where(keep, "Kept", "Excluded")), x="DR1TKCAL", color="kept", nbins=80,
                       color_discrete_map={"Kept": BLUE, "Excluded": ORANGE}, barmode="overlay",
                       labels={"DR1TKCAL": "Reported energy (kcal)", "kept": ""}, title="Reported energy intake")
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.markdown(
        """
**Other corrections applied in the notebook**

| Problem | Action |
|---|---|
| pandas reads SAS-transport zeros as 5.4 × 10⁻⁷⁹ | Restored to exact 0 on loading |
| "Refused" / "Don't know" codes (7, 9, 77, 99) | Set to missing, so they are not treated as real categories |
| Plain water > 10 litres in one day (2 values: 15.4 L, 26.9 L) | Set to missing (a recording error), then imputed |
| Age capped at 80, income-to-poverty capped at 5 | Kept: deliberate CDC privacy top-coding, noted as a limitation |
"""
    )

# ------------------------------------------------------------------ 3. feature engineering
with tab_fe:
    st.markdown("Raw nutrient amounts mostly measure **how much food was reported**, so they are highly correlated with "
                "total energy (and distorted by under-reporting). The **nutrient density method** divides by energy so the "
                "feature describes **diet composition**.")
    pairs = {"Protein": ("DR1TPROT", "pct_protein"), "Carbohydrate": ("DR1TCARB", "pct_carb"),
             "Total fat": ("DR1TTFAT", "pct_fat"), "Saturated fat": ("DR1TSFAT", "pct_satfat"),
             "Sugar": ("DR1TSUGR", "pct_sugar"), "Fibre": ("DR1TFIBE", "fibre_per_1000kcal"),
             "Sodium": ("DR1TSODI", "sodium_per_1000kcal"), "Potassium": ("DR1TPOTA", "potassium_per_1000kcal"),
             "Calcium": ("DR1TCALC", "calcium_per_1000kcal"), "Cholesterol": ("DR1TCHOL", "chol_per_1000kcal")}
    nutrient = st.selectbox("Nutrient", list(pairs), index=5)
    raw, eng = pairs[nutrient]
    sample = df.sample(1500, random_state=2)
    c1, c2 = st.columns(2)
    for col, var, label in [(c1, raw, f"Raw: {NUTRIENTS[raw]}"), (c2, eng, f"Engineered: {ENGINEERED[eng]}")]:
        rho = stats.spearmanr(df[var], df["DR1TKCAL"], nan_policy="omit")[0]
        fig = px.scatter(sample, x="DR1TKCAL", y=var, opacity=0.35, color_discrete_sequence=[BLUE if var == eng else GREY],
                         labels={"DR1TKCAL": "Energy (kcal)", var: label}, title=f"{label}<br><sup>Spearman rho with energy = {rho:.2f}</sup>")
        fig.update_traces(marker_size=4)
        col.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.markdown(
        """
| Engineered feature | Formula | Reason |
|---|---|---|
| % energy from protein / carbs / fat / saturated fat / sugar / alcohol | grams × 4, 4, 9, 9, 4 or 7 kcal/g ÷ total kcal × 100 | Composition independent of portion size |
| Fibre, sodium, potassium, calcium, cholesterol, vitamin C per 1,000 kcal | amount ÷ kcal × 1,000 | Diet-quality density |
| log energy, log caffeine, log water | log(1 + x) | Reduces strong right skew; keeps zeros valid |
| Age group (20–39, 40–59, 60+) | bands of age | Prevalence peaks in middle age (inverted U), which a linear age term cannot capture |
| Weekend recall, intake vs usual, income missing | indicators | Context of the recall day; flags imputed income |
"""
    )

# ------------------------------------------------------------------ 4. missing values
with tab_missing:
    feats = C.FEATURES
    miss = df[feats].isna().sum()
    miss = miss[miss > 0].rename("missing").to_frame()
    miss["%"] = (100 * miss["missing"] / len(df)).round(2)
    c1, c2 = st.columns([1, 2])
    c1.dataframe(miss, width="stretch")
    c1.caption("Missing values among model features (categorical NaNs from 'Refused/Don't know').")
    strategy = c2.radio("Imputation strategy for income-to-poverty ratio (11.5% missing)",
                        ["median (used)", "mean", "drop rows"], horizontal=True)
    s = df["INDFMPIR"]
    if strategy.startswith("median"):
        filled, n = s.fillna(s.median()), len(s)
    elif strategy == "mean":
        filled, n = s.fillna(s.mean()), len(s)
    else:
        filled, n = s.dropna(), s.notna().sum()
    fig = go.Figure()
    fig.add_histogram(x=s.dropna(), name="Observed", marker_color=GREY, opacity=0.7, nbinsx=50)
    fig.add_histogram(x=filled, name="After strategy", marker_color=BLUE, opacity=0.55, nbinsx=50)
    fig.update_layout(barmode="overlay", title=f"Income-to-poverty ratio: {strategy} → {n:,} rows",
                      xaxis_title="Income-to-poverty ratio", yaxis_title="Participants")
    c2.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    c2.caption("Median imputation is robust to skew and keeps all 4,446 participants. Dropping rows would lose 510 people. "
               "The obesity rate is the same with and without income reported (42.2% vs 42.4%), and the `income_missing` "
               "flag lets the model distinguish imputed values. In the models, imputation is fitted on training data only.")

# ------------------------------------------------------------------ 5. scaling
with tab_scale:
    st.markdown("**Scaling** matters for distance-based (KNN) and penalised (Logistic Regression) models, which treat all "
                "features as comparable. Tree models split one feature at a time and are unaffected.")
    c1, c2 = st.columns(2)
    feat = c1.selectbox("Feature", ["sodium_per_1000kcal", "pct_protein", "RIDAGEYR", "log_kcal", "fibre_per_1000kcal"],
                        format_func=lambda f: {**ENGINEERED, "RIDAGEYR": "Age (years)"}.get(f, f))
    scaler_name = c2.radio("Scaler", ["StandardScaler (used)", "MinMaxScaler", "RobustScaler", "None"], horizontal=True)
    values = df[[feat]].dropna()
    scaler = {"StandardScaler (used)": StandardScaler(), "MinMaxScaler": MinMaxScaler(),
              "RobustScaler": RobustScaler(), "None": None}[scaler_name]
    scaled = values.values if scaler is None else scaler.fit_transform(values)
    fig = px.histogram(x=scaled.ravel(), nbins=60, color_discrete_sequence=[BLUE],
                       labels={"x": f"{feat} after {scaler_name.split(' ')[0]}"},
                       title=f"mean {scaled.mean():.2f} · SD {scaled.std():.2f} · range {scaled.min():.2f} to {scaled.max():.2f}")
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.markdown("Categorical codes (sex, ethnicity, education, …) are **one-hot encoded**: ethnicity code 6 is a label, "
                "not twice code 3. Binary variables keep a single column (`drop='if_binary'`).")

# ------------------------------------------------------------------ 6. leakage and split
with tab_split:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Excluded from the predictors**")
        st.dataframe(pd.DataFrame({
            "variable": ["BMXBMI, BMXWT, BMXHT, BMIWT", "DRQSDIET, DRQSDT1", "WTDRD1, DR1DRSTZ, RIDEXPRG"],
            "reason": ["Leakage: BMI = weight / height²", "Reverse causation: people diet *because* of their weight",
                       "Administrative (weight kept aside for weighted evaluation)"]}), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Stratified 70 / 15 / 15 split**")
        split = df.groupby("split")["obese"].agg(rows="count", obesity_rate="mean").reindex(["train", "validation", "test"])
        split["share"] = split["rows"] / split["rows"].sum()
        st.dataframe(split.style.format({"obesity_rate": "{:.1%}", "share": "{:.0%}"}), width="stretch")
        st.caption("Training: fitting and 5-fold CV tuning · Validation: comparing models and choosing thresholds · "
                   "Test: used once for the final estimate.")

footer()
