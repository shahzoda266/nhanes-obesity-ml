import streamlit as st

from common import PLOT_CONFIG, footer, load_data, load_meta, load_result, weighted_rate

df = load_data()
meta = load_meta()
test = load_result("test_metrics.csv", index=True)
final = meta["final_model"]

st.title("Can one day of diet predict obesity?")
st.markdown(
    "An end-to-end machine-learning project on the U.S. **National Health and Nutrition Examination "
    "Survey (NHANES), August 2021 – August 2023**. It predicts whether an adult has **obesity "
    "(measured BMI ≥ 30 kg/m²)** from a single 24-hour dietary recall plus demographic information, "
    "and asks how much the *diet* adds beyond *who the person is*."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Adults analysed", f"{len(df):,}")
c2.metric("Obesity rate (sample)", f"{df['obese'].mean():.1%}",
          help="Survey-weighted U.S. estimate shown in the Data explorer")
c3.metric("Model features", len(meta["features"]))
c4.metric("Test AUC (final model)", f"{test.loc[final, 'ROC-AUC']:.3f}", help=f"{final}. 0.5 = guessing, 1.0 = perfect")

st.subheader("Key findings")
st.markdown(
    """
- **Weak but real signal.** All four models (Logistic Regression, KNN, Random Forest, Gradient Boosting) reach a
  test ROC-AUC of about **0.62–0.65**, against **0.50** for the baseline. Across 20 repeated cross-validation splits
  they are within about 0.01 of each other, so the simplest and most transparent model, **Logistic Regression**,
  was chosen.
- **Diet composition matters; reported quantity does not.** Sodium and fibre *density* carry signal, while
  reported energy is unrelated to BMI. This is a sign of **under-reporting** among people with higher BMI.
- **Diet adds about +0.02 AUC** beyond demographics alone.
- **Fairness.** Using ethnicity as a feature makes the model assign group-average risk (it almost never flags Asian
  adults and almost always flags Black adults). An ethnicity-free model is much fairer for about −0.01 AUC.
"""
)

st.subheader("How to use this app")
cols = st.columns(5)
steps = [
    ("Data explorer", "Interactive dashboard: filter the cohort and explore distributions, prevalence and correlations."),
    ("Preprocessing", "See every cleaning step, and try imputation, scaling and feature-engineering choices yourself."),
    ("Train a model", "Pick an algorithm, hyperparameters and feature set, then train and cross-validate live."),
    ("Evaluation", "Compare the tuned models on the held-out test set, move the decision threshold, check fairness."),
    ("Predict", "Enter a person's diet and demographics to get a risk estimate, with an explanation."),
]
for col, (title, text) in zip(cols, steps):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(text)

with st.expander("Data source and licence"):
    st.markdown(
        """
Three public-use files from CDC's National Center for Health Statistics, joined on the participant ID `SEQN`:

| File | Content | Records |
|---|---|---|
| [DEMO_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm) | Demographics and survey weights | 11,933 |
| [DR1TOT_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DR1TOT_L.htm) | Day-1 dietary recall, total nutrients | 8,860 |
| [BMX_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm) | Body measures (BMI, the target only) | 8,860 |

NHANES public-use data are released by a U.S. federal agency and may be used for statistical analysis and
reporting under the [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html), which
prohibits any attempt to identify participants. The data were downloaded directly from CDC, not from Kaggle.
"""
    )

st.warning("This is an educational project. It is **not** a medical or diagnostic tool.", icon="⚠️")
footer()
