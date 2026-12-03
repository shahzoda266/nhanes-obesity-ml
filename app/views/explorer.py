import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (ALL_NAMES, BLUE, CLASS_COLORS, ENGINEERED, GREY, NUTRIENTS, ORANGE, OTHER, footer,
                    load_data, weighted_rate)

df = load_data()
st.title("Data explorer")
st.markdown(
    "An interactive dashboard of the **4,446 adults** used in this project. "
    "Use the **filters** to look at a subgroup, for example *women aged 40–59*. "
    "Every number and chart below updates to show only the people you selected."
)

# ------------------------------------------------------------------ filters
EDUCATION_ORDER = ["< 9th grade", "9-11th grade", "High school/GED", "Some college/AA", "College graduate+"]
with st.container(border=True):
    st.markdown("**Filters** · leave on *All* to see everyone")
    f1, f2, f3, f4 = st.columns(4)
    sex = f1.selectbox("Sex", ["All", "Female", "Male"])
    age = f2.slider("Age range (years)", 20, 80, (20, 80), help="CDC records everyone aged 80+ as 80")
    ethnicity = f3.selectbox("Ethnicity", ["All"] + sorted(df["Ethnicity"].unique()))
    education = f4.selectbox("Education", ["All"] + EDUCATION_ORDER)

view = df[df["RIDAGEYR"].between(*age)]
if sex != "All":
    view = view[view["Sex"] == sex]
if ethnicity != "All":
    view = view[view["Ethnicity"] == ethnicity]
if education != "All":
    view = view[view["Education"] == education]

if view.empty:
    st.warning("No participants match these filters. Try widening the age range or choosing *All*.")
    st.stop()

# ------------------------------------------------------------------ KPI tiles
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("People selected", f"{len(view):,}", help=f"Out of {len(df):,} adults in total")
k2.metric("With obesity", f"{view['obese'].mean():.1%}", help="Share of the selected people with measured BMI ≥ 30")
k3.metric("U.S. estimate", f"{weighted_rate(view):.1%}",
          help="Obesity rate re-weighted with NHANES survey weights so it represents the U.S. population "
               "(CDC's official adult figure is 40.3%)")
k4.metric("Median BMI", f"{view['BMXBMI'].median():.1f}", help="kg/m²; 30 or more = obesity")
k5.metric("Median kcal/day", f"{view['DR1TKCAL'].median():,.0f}", help="Reported energy intake on the recall day")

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
    st.caption("How many people have each BMI. Everyone to the right of the orange line counts as having obesity "
               "(the target the models predict).")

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
    st.caption("Each bar is the share of that group with obesity; the black line shows the uncertainty (95% CI). "
               "The dashed orange line is the official U.S. rate for comparison.")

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
    st.caption("Compares one variable between people without (blue) and with (orange) obesity. Box = middle 50% "
               "of people, line inside = median, dots = unusual values. Heavily overlapping boxes = weak predictor.")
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
    st.caption("Each dot is one person (up to 2,500 shown). Spearman rho near 0 means the two variables are "
               "barely related; for example, reported energy is almost unrelated to BMI.")

# ------------------------------------------------------------------ row 3: correlation matrix
st.subheader("Correlation matrix")
default_corr = ["BMXBMI", "RIDAGEYR", "INDFMPIR", "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE",
                "DR1TTFAT", "DR1TSODI", "DR1TNUMF"]
st.markdown("How strongly each pair of variables moves together. **Red** = rise together, **blue** = one rises as the "
            "other falls, **white** = unrelated. Add or remove variables in the box below.")
chosen = st.multiselect("Variables in the matrix (Spearman rank correlation)", list(ALL_NAMES),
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
