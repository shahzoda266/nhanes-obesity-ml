"""Model pipelines and hyperparameter grids.

Every model is a scikit-learn Pipeline, so imputation, scaling and encoding
are fitted on the training folds only (no information leaks from validation
or test data into preprocessing).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def make_preprocessor(scale: bool = True, numeric=None, categorical=None) -> ColumnTransformer:
    numeric = C.NUMERIC_FEATURES if numeric is None else numeric
    categorical = C.CATEGORICAL_FEATURES if categorical is None else categorical
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", categorical_pipe, categorical),
        ],
        verbose_feature_names_out=False,
    )


def model_specs(random_state: int = C.RANDOM_STATE) -> dict:
    """Name -> (pipeline, parameter grid). Grids use the 'clf__' prefix."""
    rs = random_state
    return {
        "Baseline (majority)": (
            Pipeline([("prep", make_preprocessor()), ("clf", DummyClassifier(strategy="prior"))]),
            {},
        ),
        "Logistic Regression": (
            Pipeline([
                ("prep", make_preprocessor(scale=True)),
                ("clf", LogisticRegression(solver="saga", max_iter=5000, random_state=rs)),
            ]),
            {
                "clf__l1_ratio": [0.0, 0.5, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
                "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
            },
        ),
        "K-Nearest Neighbours": (
            Pipeline([("prep", make_preprocessor(scale=True)), ("clf", KNeighborsClassifier())]),
            {
                "clf__n_neighbors": [15, 35, 75, 151],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],  # Manhattan vs Euclidean distance
            },
        ),
        "Random Forest": (
            Pipeline([
                ("prep", make_preprocessor(scale=False)),
                ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=rs)),
            ]),
            {
                "clf__max_depth": [6, 10, None],
                "clf__min_samples_leaf": [5, 20, 50],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
        "Gradient Boosting": (
            Pipeline([
                ("prep", make_preprocessor(scale=False)),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=500, early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=30, random_state=rs,
                )),
            ]),
            {
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [2, 3, 5],
                "clf__min_samples_leaf": [20, 60],
                "clf__l2_regularization": [0.0, 1.0],
            },
        ),
    }
