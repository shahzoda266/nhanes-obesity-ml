import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import PLOT_CONFIG, GREY, MODEL_COLORS, footer, load_data, load_result

from obesity_ml import config as C
from obesity_ml.modeling import make_preprocessor

df = load_data()
st.title("Train a model")
st.caption("Choose an algorithm, its hyperparameters and the feature set. The model is trained on the training split, "
           "scored with 5-fold cross-validation, and checked on the validation split. The test split is never used here.")

DEMOGRAPHIC = ["RIDAGEYR", "age_group", "INDFMPIR", "DMDHHSIZ", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "DMDMARTZ",
               "DMDBORN4", "income_missing"]
TUNED = {
    "Logistic Regression": "C = 0.1, l1_ratio = 0.5 (elastic net)",
    "K-Nearest Neighbours": "k = 151, distance weighting, Manhattan distance",
    "Random Forest": "300 trees, max_depth = 6, min_samples_leaf = 5, max_features = sqrt",
    "Gradient Boosting": "learning_rate = 0.03, max_depth = 3, min_samples_leaf = 60, L2 = 1.0",
}

left, right = st.columns([1, 2])
with left:
    algo = st.selectbox("Algorithm", list(MODEL_COLORS))
    st.caption(f"Tuned in the notebook: {TUNED[algo]}")
    if algo == "Logistic Regression":
        c = st.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0], value=0.1)
        l1 = st.select_slider("l1_ratio (0 = ridge, 1 = lasso)", [0.0, 0.25, 0.5, 0.75, 1.0], value=0.5)
        clf = LogisticRegression(C=c, l1_ratio=l1, solver="saga", max_iter=5000, random_state=C.RANDOM_STATE)
        scale = True
    elif algo == "K-Nearest Neighbours":
        k = st.slider("n_neighbors (k)", 1, 301, 151, step=2)
        weights = st.radio("weights", ["uniform", "distance"], index=1, horizontal=True)
        p = st.radio("distance", [1, 2], index=0, horizontal=True, format_func={1: "Manhattan", 2: "Euclidean"}.get)
        clf = KNeighborsClassifier(n_neighbors=k, weights=weights, p=p)
        scale = True
    elif algo == "Random Forest":
        n_trees = st.slider("n_estimators", 50, 500, 300, step=50)
        depth = st.select_slider("max_depth", [2, 4, 6, 10, 20, None], value=6, format_func=lambda v: "None (full)" if v is None else v)
        leaf = st.slider("min_samples_leaf", 1, 100, 5)
        clf = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, min_samples_leaf=leaf, max_features="sqrt",
                                     n_jobs=-1, random_state=C.RANDOM_STATE)
        scale = False
    else:
        lr = st.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.3], value=0.03)
        depth = st.slider("max_depth", 1, 8, 3)
        leaf = st.slider("min_samples_leaf", 5, 200, 60, step=5)
        l2 = st.select_slider("l2_regularization", [0.0, 0.1, 1.0, 10.0], value=1.0)
        clf = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, min_samples_leaf=leaf,
                                             l2_regularization=l2, max_iter=500, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=30, random_state=C.RANDOM_STATE)
        scale = False
    feature_set = st.radio("Feature set", ["Demographics + diet", "Demographics only", "Diet only"])
    drop_eth = st.checkbox("Leave out ethnicity", value=False, help="See the Fairness tab on the Evaluation page")
    go_button = st.button("Train and evaluate", type="primary", width="stretch")

features = {"Demographics + diet": C.FEATURES, "Demographics only": DEMOGRAPHIC,
            "Diet only": [f for f in C.FEATURES if f not in DEMOGRAPHIC]}[feature_set]
if drop_eth:
    features = [f for f in features if f != "RIDRETH3"]
numeric = [f for f in C.NUMERIC_FEATURES if f in features]
categorical = [f for f in C.CATEGORICAL_FEATURES if f in features]

train, val = df[df["split"] == "train"], df[df["split"] == "validation"]

with right:
    if not go_button and "train_result" not in st.session_state:
        st.info("Set the options on the left and press **Train and evaluate**.")
    if go_button:
        pipe = Pipeline([("prep", make_preprocessor(scale=scale, numeric=numeric, categorical=categorical)), ("clf", clf)])
        with st.spinner("Training with 5-fold cross-validation…"):
            t0 = time.time()
            cv = StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE)
            cv_scores = cross_val_score(pipe, train[features], train["obese"], cv=cv, scoring="roc_auc", n_jobs=-1)
            pipe.fit(train[features], train["obese"])
            p_train = pipe.predict_proba(train[features])[:, 1]
            p_val = pipe.predict_proba(val[features])[:, 1]
            st.session_state["train_result"] = dict(
                algo=algo, features=feature_set + (" (no ethnicity)" if drop_eth else ""), n_features=len(features),
                cv_mean=cv_scores.mean(), cv_sd=cv_scores.std(), cv_scores=cv_scores,
                train_auc=roc_auc_score(train["obese"], p_train), val_auc=roc_auc_score(val["obese"], p_val),
                roc=roc_curve(val["obese"], p_val), seconds=time.time() - t0)
            history = st.session_state.setdefault("history", [])
            r = st.session_state["train_result"]
            shown = ("C", "l1_ratio", "n_neighbors", "weights", "p", "n_estimators", "max_depth",
                     "min_samples_leaf", "learning_rate", "l2_regularization")
            settings = ", ".join(f"{k}={v}" for k, v in clf.get_params().items() if k in shown)
            history.append({"model": algo, "features": r["features"], "settings": settings,
                            "CV AUC": round(r["cv_mean"], 3), "train AUC": round(r["train_auc"], 3),
                            "validation AUC": round(r["val_auc"], 3)})

    if "train_result" in st.session_state:
        r = st.session_state["train_result"]
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m1.metric("CV AUC (5-fold)", f"{r['cv_mean']:.3f}", help=f"± {r['cv_sd']:.3f} SD across folds")
        m2.metric("Validation AUC", f"{r['val_auc']:.3f}")
        m3.metric("Training AUC", f"{r['train_auc']:.3f}")
        gap = r["train_auc"] - r["cv_mean"]
        m4.metric("Overfitting gap", f"{gap:.3f}", "overfitting" if gap > 0.15 else "ok",
                  delta_color="inverse" if gap > 0.15 else "off")
        fpr, tpr, _ = r["roc"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"), name="No skill")
        fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=MODEL_COLORS[r["algo"]], width=2.5),
                        name=f"{r['algo']} (AUC {r['val_auc']:.3f})",
                        hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>")
        fig.update_layout(title="Validation ROC curve",
                          xaxis_title="False positive rate (1 − TNR)", yaxis_title="True positive rate (TPR)",
                          height=420, legend=dict(x=0.55, y=0.08))
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
        st.caption(f"{r['features']} · {r['n_features']} features · trained in {r['seconds']:.1f}s · "
                   "fold-by-fold CV AUC: " + ", ".join(f"{s:.3f}" for s in r["cv_scores"]))

if st.session_state.get("history"):
    st.subheader("Your experiments")
    st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, width="stretch")
    sel = load_result("model_selection.csv", index=True)
    with st.expander("Reference: tuned results from the notebook (grid search)"):
        st.dataframe(sel.round(3), width="stretch")

footer()
