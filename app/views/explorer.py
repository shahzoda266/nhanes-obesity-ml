import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (ALL_NAMES, BLUE, CLASS_COLORS, ENGINEERED, GREY, NUTRIENTS, ORANGE, OTHER, footer,
                    load_data, weighted_rate)

df = load_data()
st.title("Data explorer")
st.caption("Interactive dashboard of the analytic cohort (adults 20+, reliable recall, plausible energy intake). "
           "All filters apply to every chart on this page.")

# ------------------------------------------------------------------ filters (one row)
f1, f2, f3, f4 = st.columns([1, 1.4, 2, 2])
sex = f1.segmented_control("Sex", ["Female", "Male"], selection_mode="multi", default=["Female", "Male"]) or []
age = f2.slider("Age", 20, 80, (20, 80), help="CDC codes everyone aged 80+ as 80")
ethnicity = f3.multiselect("Ethnicity", sorted(df["Ethnicity"].unique()), default=sorted(df["Ethnicity"].unique()))
education = f4.multiselect("Education", [e for e in ["< 9th grade", "9-11th grade", "High school/GED",
                                                      "Some college/AA", "College graduate+"]],
                           default=["< 9th grade", "9-11th grade", "High school/GED", "Some college/AA", "College graduate+"])

view = df[df["Sex"].isin(sex) & df["RIDAGEYR"].between(*age) & df["Ethnicity"].isin(ethnicity)
          & (df["Education"].isin(education) | df["Education"].isna())]

if view.empty:
    st.warning("No participants match these filters.")
    st.stop()

# ------------------------------------------------------------------ KPI tiles
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Participants", f"{len(view):,}", f"{len(view) - len(df):,} vs all" if len(view) < len(df) else None,
          delta_color="off")
k2.metric("Obesity rate (sample)", f"{view['obese'].mean():.1%}")
k3.metric("Obesity rate (U.S. weighted)", f"{weighted_rate(view):.1%}",
          help="Weighted with the dietary day-1 survey weight WTDRD1. CDC's published adult figure is 40.3%.")
k4.metric("Median BMI", f"{view['BMXBMI'].median():.1f}")
k5.metric("Median energy intake", f"{view['DR1TKCAL'].median():,.0f} kcal")

# ------------------------------------------------------------------ row 1
left, right = st.columns(2)
with left:
    fig = px.histogram(view, x="BMXBMI", nbins=60, color_discrete_sequence=[GREY],
                       labels={"BMXBMI": "BMI (kg/m²)"}, title="Distribution of measured BMI")
    fig.add_vline(x=30, line_color=ORANGE, line_width=2, annotation_text="Obesity cut-off (30)",
                  annotation_position="top right")
    fig.update_traces(marker_line_color="white", marker_line_width=0.5,
                      hovertemplate="BMI %{x}<br>%{y} people<extra></extra>")
    fig.update_layout(yaxis_title="Participants", bargap=0.02)
    st.plotly_chart(fig, width="stretch")

with right:
    group = st.selectbox("Obesity prevalence by", ["Age group", "Sex", "Ethnicity", "Education", "Income group",
                                                    "Intake vs usual"], key="group")
    g = view.groupby(group, observed=True)["obese"].agg(["mean", "count"]).reset_index()
    g["ci"] = 1.96 * np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
    fig = go.Figure(go.Bar(x=g[group].astype(str), y=g["mean"], marker_color=BLUE,
                           error_y=dict(type="data", array=g["ci"], color="#666666", thickness=1.2),
                           customdata=g["count"],
                           hovertemplate="%{x}<br>Obesity rate %{y:.1%}<br>n = %{customdata}<extra></extra>"))
    fig.add_hline(y=0.403, line_dash="dash", line_color=ORANGE, layer="above", annotation_text="U.S. 40.3%",
                  annotation_position="top right")
    fig.update_layout(title=f"Obesity prevalence by {group.lower()} (95% CI)", yaxis_tickformat=".0%",
                      yaxis_range=[0, 0.8])
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ row 2
left, right = st.columns(2)
numeric_options = {**NUTRIENTS, **ENGINEERED, **{k: v for k, v in OTHER.items() if k != "BMXBMI"}}
with left:
    var = st.selectbox("Compare a variable between classes", list(numeric_options), index=4,
                       format_func=numeric_options.get, key="box")
    fig = px.box(view, x="Obesity status", y=var, color="Obesity status", color_discrete_map=CLASS_COLORS,
                 category_orders={"Obesity status": ["Not obese", "Obese"]}, points="outliers",
                 labels={var: numeric_options[var]}, title=f"{numeric_options[var]} by obesity status")
    fig.update_traces(marker=dict(size=3, opacity=0.4))
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Box = middle 50% of people, line = median, whiskers = 1.5 × IQR, dots = outliers.")
with right:
    c1, c2 = st.columns(2)
    xvar = c1.selectbox("Scatter: x", list(numeric_options), index=0, format_func=numeric_options.get)
    yvar = c2.selectbox("Scatter: y", ["BMXBMI"] + list(numeric_options), index=0, format_func=ALL_NAMES.get)
    sample = view.sample(min(len(view), 2500), random_state=1)
    fig = px.scatter(sample, x=xvar, y=yvar, color="Obesity status", color_discrete_map=CLASS_COLORS, opacity=0.45,
                     labels={xvar: ALL_NAMES[xvar], yvar: ALL_NAMES[yvar]},
                     category_orders={"Obesity status": ["Not obese", "Obese"]},
                     title=f"{ALL_NAMES[yvar]} vs {ALL_NAMES[xvar]}", hover_data={"RIDAGEYR": True, "Sex": True})
    fig.update_traces(marker_size=5)
    rho = view[[xvar, yvar]].corr(method="spearman").iloc[0, 1]
    fig.add_annotation(xref="paper", yref="paper", x=0.99, y=0.99, showarrow=False,
                       text=f"Spearman rho = {rho:.2f}", font_color="#666666")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ row 3: correlation matrix
st.subheader("Correlation matrix")
default_corr = ["BMXBMI", "RIDAGEYR", "INDFMPIR", "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE",
                "DR1TTFAT", "DR1TSODI", "DR1TNUMF"]
chosen = st.multiselect("Variables (Spearman rank correlation, suited to skewed data)", list(ALL_NAMES),
                        default=default_corr, format_func=ALL_NAMES.get)
if len(chosen) >= 2:
    corr = view[chosen].corr(method="spearman")
    names = [ALL_NAMES[c] for c in chosen]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1,
                               colorscale=[[0, "#1b64be"], [0.5, "#efefef"], [1, "#ec4647"]],
                               text=np.round(corr.values, 2), texttemplate="%{text}", textfont_size=10,
                               hovertemplate="%{y} × %{x}<br>rho = %{z:.2f}<extra></extra>",
                               colorbar=dict(title="rho")))
    fig.update_layout(height=520, yaxis_autorange="reversed", xaxis_showgrid=False, yaxis_showgrid=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Raw nutrient amounts are strongly correlated with energy (collinearity), and every variable is only "
               "weakly related to BMI. Try adding the engineered *per 1,000 kcal* features to see the collinearity drop.")

# ------------------------------------------------------------------ data table
with st.expander("View and download the filtered data"):
    cols = ["SEQN", "Sex", "RIDAGEYR", "Ethnicity", "Education", "INDFMPIR", "BMXBMI", "Obesity status"] + list(NUTRIENTS)
    table = view[cols].rename(columns=ALL_NAMES)
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False).encode(), "nhanes_filtered.csv", "text/csv")

footer()
