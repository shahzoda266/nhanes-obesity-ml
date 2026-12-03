import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from common import PLOT_CONFIG, BLUE, GREY, MODEL_COLORS, ORANGE, footer, load_meta, load_result

meta = load_meta()
final = meta["final_model"]
preds = load_result("test_predictions.csv")
y = preds["obese"].values

st.title("Evaluation")
st.caption("All results on this page use the **held-out test set** (667 adults), which was used only once, after "
           f"model selection. Final model: **{final}**.")

tab_compare, tab_threshold, tab_robust, tab_fair, tab_explain = st.tabs(
    ["Model comparison", "Threshold & confusion matrix", "Is the difference real?", "Fairness", "What drives predictions"])

# ------------------------------------------------------------------ comparison
with tab_compare:
    metrics = load_result("test_metrics.csv", index=True)
    order = ["TPR (Recall)", "TNR (Specificity)", "Precision", "F1", "Balanced accuracy", "ROC-AUC", "PR-AUC",
             "Brier score", "threshold"]
    st.dataframe(metrics[order].style.format("{:.3f}")
                 .highlight_max(subset=["ROC-AUC", "PR-AUC", "Balanced accuracy"], color="#cce3fd")
                 .highlight_min(subset=["Brier score"], color="#cce3fd"), width="stretch")
    st.caption("Thresholds were chosen on the validation set (Youden's J). TPR and recall are the same quantity. "
               "Lower Brier score = better-calibrated probabilities. Shaded = best value in the column.")
    c1, c2 = st.columns(2)
    roc_fig, pr_fig = go.Figure(), go.Figure()
    roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"), name="No skill")
    pr_fig.add_hline(y=y.mean(), line_dash="dash", line_color=GREY, annotation_text=f"No skill ({y.mean():.2f})",
                     annotation_position="bottom left")
    for name, colour in MODEL_COLORS.items():
        fpr, tpr, _ = roc_curve(y, preds[name])
        roc_fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=colour, width=2),
                            name=f"{name} ({roc_auc_score(y, preds[name]):.3f})",
                            hovertemplate=name + "<br>FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>")
        prec, rec, _ = precision_recall_curve(y, preds[name])
        pr_fig.add_scatter(x=rec, y=prec, mode="lines", line=dict(color=colour, width=2),
                           name=f"{name} ({average_precision_score(y, preds[name]):.3f})",
                           hovertemplate=name + "<br>Recall %{x:.2f} · Precision %{y:.2f}<extra></extra>")
    roc_fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate",
                          height=430, legend=dict(x=0.45, y=0.05))
    pr_fig.update_layout(title="Precision-recall curves", xaxis_title="Recall", yaxis_title="Precision",
                         yaxis_range=[0.3, 1], height=430, legend=dict(x=0.4, y=0.98))
    c1.plotly_chart(roc_fig, width="stretch", config=PLOT_CONFIG)
    c2.plotly_chart(pr_fig, width="stretch", config=PLOT_CONFIG)

# ------------------------------------------------------------------ threshold
with tab_threshold:
    c1, c2 = st.columns([1, 2])
    model = c1.selectbox("Model", list(MODEL_COLORS), index=list(MODEL_COLORS).index(final))
    default_thr = float(meta["thresholds"][model])
    thr = c1.slider("Decision threshold", 0.05, 0.95, round(default_thr, 2), 0.01,
                    help=f"Validation-chosen threshold: {default_thr:.3f}. Lower = catch more cases, more false alarms.")
    p = preds[model].values
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    c1.metric("TPR (recall)", f"{tpr:.1%}", help="Share of adults with obesity who are flagged")
    c1.metric("TNR (specificity)", f"{tnr:.1%}", help="Share of adults without obesity who are cleared")
    c1.metric("Precision", f"{prec:.1%}" if tp + fp else "–", help="Share of flagged adults who really have obesity")
    c1.metric("People flagged", f"{tp + fp} of {len(y)}")
    z = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted not obese", "Predicted obese"], y=["Not obese", "Obese"],
                               colorscale=[[0, "#cce3fd"], [1, "#1757ac"]], showscale=False, xgap=3, ygap=3,
                               text=[[f"TN<br>{tn}", f"FP<br>{fp}"], [f"FN<br>{fn}", f"TP<br>{tp}"]],
                               texttemplate="%{text}", textfont=dict(size=18),
                               hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_layout(title=f"Confusion matrix (threshold {thr:.2f})", yaxis_autorange="reversed", height=360,
                      xaxis_showgrid=False, yaxis_showgrid=False)
    c2.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    grid = np.linspace(0.05, 0.95, 91)
    rates = pd.DataFrame([{"t": t, "TPR": ((p >= t) & (y == 1)).sum() / (y == 1).sum(),
                           "TNR": ((p < t) & (y == 0)).sum() / (y == 0).sum()} for t in grid])
    tfig = go.Figure()
    tfig.add_scatter(x=rates.t, y=rates.TPR, name="TPR", line=dict(color=ORANGE, width=2))
    tfig.add_scatter(x=rates.t, y=rates.TNR, name="TNR", line=dict(color=BLUE, width=2))
    tfig.add_vline(x=thr, line_dash="dash", line_color="#191919")
    tfig.update_layout(title="Sensitivity-specificity trade-off", xaxis_title="Threshold", yaxis_title="Rate",
                       height=300, hovermode="x unified")
    c2.plotly_chart(tfig, width="stretch", config=PLOT_CONFIG)

# ------------------------------------------------------------------ robustness
with tab_robust:
    boot = load_result("bootstrap_auc_test.csv", index=True)
    fig = go.Figure()
    for i, (name, r) in enumerate(boot.iterrows()):
        fig.add_scatter(x=[r["95% CI low"], r["95% CI high"]], y=[name, name], mode="lines",
                        line=dict(color=MODEL_COLORS[name], width=4), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=[r["AUC"]], y=[name], mode="markers", marker=dict(color=MODEL_COLORS[name], size=13,
                        line=dict(color="white", width=2)), showlegend=False,
                        hovertemplate=f"{name}<br>AUC %{{x:.3f}}<br>95% CI {r['95% CI low']:.3f}–{r['95% CI high']:.3f}<extra></extra>")
    fig.add_vline(x=0.5, line_dash="dash", line_color=GREY, annotation_text="no skill")
    fig.update_layout(title="Test AUC with 95% confidence intervals",
                      xaxis_title="ROC-AUC", xaxis_range=[0.45, 0.75], height=320)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    rcv = load_result("repeated_cv.csv", index=True)
    st.markdown("**Repeated cross-validation on the whole dataset (5 folds × 4 repeats = 20 splits)**")
    st.dataframe(rcv.style.format("{:.3f}", subset=rcv.columns[:-1]), width="stretch")
    st.info("On the single test split the tree models look about 0.03 AUC better than Logistic Regression, but across "
            "20 different splits the four models are within about 0.01 of each other, while a single split varies by "
            "about ±0.02. The differences are mostly sampling noise, so the simplest, most interpretable model was kept.",
            icon="ℹ️")

# ------------------------------------------------------------------ fairness
with tab_fair:
    fair = load_result("fairness_ethnicity.csv", index=True)
    choice = st.radio("Model", ["With ethnicity as a feature", "Without ethnicity"], horizontal=True)
    suffix = "with" if choice.startswith("With") else "without"
    fig = go.Figure()
    fig.add_bar(x=fair.index, y=fair[f"TPR {suffix}"], name="TPR (recall)", marker_color=ORANGE,
                hovertemplate="%{x}<br>TPR %{y:.2f}<extra></extra>")
    fig.add_bar(x=fair.index, y=fair[f"TNR {suffix}"], name="TNR (specificity)", marker_color=BLUE,
                hovertemplate="%{x}<br>TNR %{y:.2f}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, yaxis_range=[0, 1.05],
                      title=f"Error rates by ethnicity ({choice.lower()})",
                      height=420)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    show = fair[["n", "obesity rate", f"TPR {suffix}", f"TNR {suffix}", f"within-group AUC {suffix}"]]
    st.dataframe(show.style.format({"obesity rate": "{:.1%}", f"TPR {suffix}": "{:.2f}", f"TNR {suffix}": "{:.2f}",
                                    f"within-group AUC {suffix}": "{:.3f}"}), width="stretch")
    st.markdown(
        "- **With ethnicity**, the model mostly assigns each group's *average* risk: Asian adults with obesity are almost "
        "never flagged, and nearly all Black and Mexican American adults are flagged. Within-group AUC is about 0.5 for these groups.\n"
        "- **Without ethnicity**, the gaps between groups shrink substantially, the within-group AUCs are unchanged, and overall "
        "AUC drops by only about 0.01. The ethnicity-free model is recommended for any real use.\n"
        "- BMI ≥ 30 is itself less valid for Asian populations; WHO (2004) recommends lower action points.")

# ------------------------------------------------------------------ explanation
with tab_explain:
    c1, c2 = st.columns(2)
    imp = load_result("permutation_importance.csv").head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["mean AUC drop"], y=imp["label"], orientation="h", marker_color=BLUE,
                           error_x=dict(type="data", array=imp["SD"], color="#666666"),
                           hovertemplate="%{y}<br>AUC drop %{x:.3f}<extra></extra>"))
    fig.update_layout(title="What the model relies on most", height=480)
    c1.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    odds = load_result("odds_ratios.csv")
    odds = odds[odds["coefficient"] != 0].head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=odds["odds ratio"] - 1, base=1, y=odds["label"], orientation="h",
                           marker_color=[ORANGE if v > 1 else BLUE for v in odds["odds ratio"]],
                           customdata=odds["odds ratio"], hovertemplate="%{y}<br>OR %{customdata:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_color="#191919")
    fig.update_layout(title="Odds ratios", height=480, xaxis_title="Odds ratio")
    c2.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    c1.caption("Longer bar = the model gets worse when that feature is scrambled, so it relies on it more.")
    c2.caption(":orange[**Orange**] = raises the odds of obesity · :blue[**Blue**] = lowers them.")
    abl = load_result("ablation.csv", index=True)
    st.markdown("**Ablation: how much does diet add?**")
    st.dataframe(abl.style.format({"CV AUC mean": "{:.3f}", "CV AUC SD": "{:.3f}", "test AUC": "{:.3f}"}), width="stretch")
    st.caption("Fewer foods reported and 'ate much less than usual' raise the predicted odds, a signature of "
               "under-reporting rather than a causal effect. All effects are associations, not causes.")

footer()
