import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, LABELS, ORANGE, footer, load_data, load_meta, load_model

from obesity_ml import config as C
from obesity_ml.features import engineer_features

df = load_data()
meta = load_meta()
st.title("Predict obesity risk")
st.caption("Enter one day of food intake and some background information. The defaults are the medians of the cohort. "
           "Educational demonstration only: it is not a diagnosis, and measured BMI is always more accurate.")

fair = st.toggle("Use the ethnicity-free model (recommended, see the Fairness tab on the Evaluation page)", value=True)
model = load_model("final_model_no_ethnicity" if fair else "final_model")
threshold = meta["threshold_no_ethnicity"] if fair else meta["threshold"]


def med(col):
    return float(df[col].median())


with st.form("person"):
    st.subheader("About the person")
    a1, a2, a3, a4 = st.columns(4)
    age = a1.number_input("Age (years)", 20, 80, 45)
    sex = a2.selectbox("Sex", [1, 2], format_func=LABELS["RIAGENDR"].get, index=1)
    eth = a3.selectbox("Ethnicity", list(LABELS["RIDRETH3"]), index=2, format_func=LABELS["RIDRETH3"].get,
                       disabled=fair, help="Not used by the ethnicity-free model")
    edu = a4.selectbox("Education", list(LABELS["DMDEDUC2"]), index=3, format_func=LABELS["DMDEDUC2"].get)
    b1, b2, b3, b4 = st.columns(4)
    mar = b1.selectbox("Marital status", list(LABELS["DMDMARTZ"]), format_func=LABELS["DMDMARTZ"].get)
    born = b2.selectbox("Country of birth", [1, 2], format_func=LABELS["DMDBORN4"].get)
    hh = b3.number_input("Household size", 1, 7, 2)
    income_known = b4.checkbox("Income known", value=True)
    pir = b4.slider("Income-to-poverty ratio", 0.0, 5.0, 3.0, 0.1, disabled=not income_known,
                    help="Family income ÷ poverty threshold; 5 = 5 or more")

    st.subheader("Yesterday's food and drink (24-hour recall)")
    c = st.columns(4)
    kcal = c[0].number_input("Energy (kcal)", 500, 4000, int(med("DR1TKCAL")), 50)
    prot = c[1].number_input("Protein (g)", 0.0, 400.0, round(med("DR1TPROT"), 0))
    carb = c[2].number_input("Carbohydrate (g)", 0.0, 900.0, round(med("DR1TCARB"), 0))
    sugr = c[3].number_input("Total sugars (g)", 0.0, 600.0, round(med("DR1TSUGR"), 0))
    c = st.columns(4)
    fat = c[0].number_input("Total fat (g)", 0.0, 400.0, round(med("DR1TTFAT"), 0))
    sfat = c[1].number_input("Saturated fat (g)", 0.0, 200.0, round(med("DR1TSFAT"), 0))
    fibre = c[2].number_input("Fibre (g)", 0.0, 120.0, round(med("DR1TFIBE"), 0))
    sodium = c[3].number_input("Sodium (mg)", 0.0, 15000.0, round(med("DR1TSODI"), -1), 50.0)
    c = st.columns(4)
    pota = c[0].number_input("Potassium (mg)", 0.0, 12000.0, round(med("DR1TPOTA"), -1), 50.0)
    calc = c[1].number_input("Calcium (mg)", 0.0, 6000.0, round(med("DR1TCALC"), -1), 50.0)
    chol = c[2].number_input("Cholesterol (mg)", 0.0, 2500.0, round(med("DR1TCHOL"), -1), 10.0)
    vitc = c[3].number_input("Vitamin C (mg)", 0.0, 1000.0, round(med("DR1TVC"), 0))
    c = st.columns(4)
    caff = c[0].number_input("Caffeine (mg)", 0.0, 2500.0, round(med("DR1TCAFF"), 0), 10.0)
    alco = c[1].number_input("Alcohol (g)", 0.0, 300.0, 0.0)
    water = c[2].number_input("Plain water (g ≈ ml)", 0.0, 10000.0, round(med("DR1_320Z"), -1), 100.0)
    nfoods = c[3].number_input("Number of foods/drinks reported", 1, 50, int(med("DR1TNUMF")))
    c = st.columns(2)
    day = c[0].selectbox("Day of the recall", [1, 2, 3, 4, 5, 6, 7], index=3,
                         format_func=dict(zip(range(1, 8), ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday",
                                                            "Friday", "Saturday"])).get)
    usual = c[1].selectbox("Compared with a usual day, intake was", [2, 1, 3], format_func=LABELS["DR1_300"].get)
    submitted = st.form_submit_button("Estimate risk", type="primary")

raw = pd.DataFrame([{
    "RIDAGEYR": age, "RIAGENDR": sex, "RIDRETH3": eth, "DMDEDUC2": edu, "DMDMARTZ": mar, "DMDBORN4": born,
    "DMDHHSIZ": hh, "INDFMPIR": pir if income_known else np.nan, "DR1TNUMF": nfoods, "DR1TKCAL": kcal,
    "DR1TPROT": prot, "DR1TCARB": carb, "DR1TSUGR": sugr, "DR1TFIBE": fibre, "DR1TTFAT": fat, "DR1TSFAT": sfat,
    "DR1TCHOL": chol, "DR1TSODI": sodium, "DR1TPOTA": pota, "DR1TCALC": calc, "DR1TVC": vitc, "DR1TCAFF": caff,
    "DR1TALCO": alco, "DR1_320Z": water, "DR1DAY": day, "DR1_300": usual,
}])
features = [f for f in C.FEATURES if not (fair and f == "RIDRETH3")]
X = engineer_features(raw)[features]
proba = float(model.predict_proba(X)[0, 1])
flag = proba >= threshold

st.divider()
r1, r2 = st.columns([1, 1.4])
with r1:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * proba, number=dict(suffix="%", font_size=46),
        title=dict(text="Estimated probability of obesity"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ORANGE if flag else BLUE, thickness=0.35),
                   steps=[dict(range=[0, 100 * threshold], color="#eef5fe"), dict(range=[100 * threshold, 100], color="#fdeee6")],
                   threshold=dict(line=dict(color="#191919", width=3), value=100 * threshold))))
    gauge.update_layout(height=300, margin=dict(t=60, b=10))
    st.plotly_chart(gauge, width="stretch")
    if flag:
        st.error(f"**Flagged as higher risk**: above the screening threshold of {threshold:.0%}.", icon="⚠️")
    else:
        st.success(f"**Not flagged**: below the screening threshold of {threshold:.0%}.", icon="✅")
    st.caption(f"For comparison, 42% of adults in the cohort have obesity. The model's probabilities rarely leave the "
               f"20–65% range: one day of diet carries only a weak signal (test AUC about 0.62).")

with r2:
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    z = prep.transform(X)[0]
    names = prep.get_feature_names_out()
    contrib = pd.Series(clf.coef_[0] * z, index=names)
    groups = {}
    for name, value in contrib.items():
        base = next((f for f in C.CATEGORICAL_FEATURES if name.startswith(f + "_")), name)
        groups[base] = groups.get(base, 0.0) + value
    pretty = {"RIDAGEYR": "Age", "INDFMPIR": "Income-to-poverty", "DMDHHSIZ": "Household size",
              "DR1TNUMF": "No. of foods reported", "log_kcal": "Energy", "pct_protein": "% energy protein",
              "pct_carb": "% energy carbohydrate", "pct_fat": "% energy fat", "pct_satfat": "% energy sat. fat",
              "pct_sugar": "% energy sugar", "pct_alcohol": "% energy alcohol", "fibre_per_1000kcal": "Fibre density",
              "sodium_per_1000kcal": "Sodium density", "potassium_per_1000kcal": "Potassium density",
              "calcium_per_1000kcal": "Calcium density", "chol_per_1000kcal": "Cholesterol density",
              "vitc_per_1000kcal": "Vitamin C density", "log_caffeine": "Caffeine", "log_water": "Plain water",
              "RIAGENDR": "Sex", "RIDRETH3": "Ethnicity", "DMDEDUC2": "Education", "DMDMARTZ": "Marital status",
              "DMDBORN4": "Country of birth", "intake_vs_usual": "Intake vs usual", "weekend_recall": "Weekend recall",
              "income_missing": "Income missing", "age_group": "Age group"}
    top = pd.Series(groups).rename(pretty)
    top = top.reindex(top.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                           marker_color=[ORANGE if v > 0 else BLUE for v in top.values],
                           hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>"))
    fig.add_vline(x=0, line_color="#191919")
    fig.update_layout(title="What pushed this estimate up (orange) or down (blue)",
                      xaxis_title="Contribution to log-odds, relative to an average person / reference group", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Logistic Regression is additive on the log-odds scale, so each bar is that feature's exact contribution "
               "(coefficient × standardised value). These are statistical associations, not causes.")

footer()
