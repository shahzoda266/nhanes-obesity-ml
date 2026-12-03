# Predicting adult obesity from one day of diet — NHANES 2021–2023

End-to-end machine-learning project for **6COSC017C-n Machine Learning and Data Analytics (CW1)**. Student ID: `00018590`.

Can a single 24-hour dietary recall, together with basic demographics, identify adults with **obesity (measured BMI ≥ 30 kg/m²)**? How much does *diet* add beyond *demographics*? And is the model fair across groups?

- **Live app:** https://nhanes-obesity-ml.streamlit.app
- **Notebook:** [`obesity_classification.ipynb`](obesity_classification.ipynb) (runs end to end in about 4 minutes)

## Headline results

| | |
|---|---|
| Analytic cohort | 4,446 U.S. adults aged 20+, 42.2% with obesity (41.3% survey-weighted; CDC published 40.3%) |
| Models | Logistic Regression, K-Nearest Neighbours, Random Forest, Gradient Boosting (+ baseline) |
| Performance | Test ROC-AUC 0.62–0.65 for all four models (baseline 0.50); within about 0.01 of each other across 20 repeated-CV splits |
| Final model | Logistic Regression (statistically tied with the best, most interpretable, well calibrated) |
| Diet's contribution | About +0.02 AUC beyond demographics; diet *composition* matters, reported *quantity* does not (under-reporting) |
| Fairness | With ethnicity as a feature the model assigns group-average risk; an ethnicity-free model is much fairer for about −0.01 AUC |

## Data

Three public-use files from the CDC National Center for Health Statistics, **downloaded directly from CDC (not Kaggle)** and joined one-to-one on the participant ID `SEQN`:

| File | Content | Records |
|---|---|---|
| [`DEMO_L`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm) | Demographics and survey weights | 11,933 |
| [`DR1TOT_L`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DR1TOT_L.htm) | Dietary interview, day-1 total nutrient intakes | 8,860 |
| [`BMX_L`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm) | Body measures (used for the target only) | 8,860 |

The raw `.xpt` files are included in `data/raw/`. If they are missing, the notebook downloads them from the CDC URLs automatically. Use of the data is governed by the [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html): statistical analysis and reporting only, and no attempt to identify participants.

## Repository structure

```
├── obesity_classification.ipynb   # the full analysis: load → EDA → preparation → models → evaluation
├── app/                           # multi-page Streamlit app
│   ├── streamlit_app.py           #   entry point (navigation)
│   ├── common.py                  #   shared loaders, labels, chart style
│   ├── views/                     #   overview, explorer, preprocessing, train, evaluate, predict
│   └── requirements.txt           #   app-only dependencies for Streamlit Community Cloud
├── obesity_ml/                    # shared Python package used by the app and the tests
│   ├── config.py  data.py  features.py  modeling.py  evaluation.py
├── tests/                         # pytest: pipeline unit tests, data checks, app smoke tests
├── data/raw/                      # original CDC .xpt files
├── data/processed/                # analytic dataset written by the notebook
├── models/                        # fitted scikit-learn pipelines (joblib)
├── results/                       # metrics tables used by the app and the report
├── figures/                       # all notebook figures as PNG
├── pyproject.toml + uv.lock       # dependency specification + exact lock file
├── requirements.txt               # same pinned versions for pip users
└── Dockerfile                     # fully containerised environment
```

## Setup and running

Requires **Python 3.12**. Choose one of the three options.

### Option A: uv (recommended, uses the lock file)

```bash
# install uv once: https://docs.astral.sh/uv/
uv sync                                   # creates .venv with the exact locked versions
uv run jupyter nbconvert --to notebook --execute --inplace obesity_classification.ipynb   # re-run the analysis
uv run streamlit run app/streamlit_app.py # start the app at http://localhost:8501
uv run pytest                             # run the test suite
```

In VS Code, you can also open the notebook, choose the `.venv` kernel and press **Run All**.

### Option B: pip

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace obesity_classification.ipynb
streamlit run app/streamlit_app.py
pytest
```

### Option C: Docker

```bash
docker build -t nhanes-obesity-ml .
docker run -p 8501:8501 nhanes-obesity-ml            # app at http://localhost:8501
docker run nhanes-obesity-ml uv run pytest            # tests inside the container
```

## Reproducibility

- **Exact dependency versions** are locked in `uv.lock` and mirrored in `requirements.txt`. The Dockerfile installs from the lock file with `uv sync --frozen`.
- **All randomness is seeded** (`RANDOM_STATE = 42`): splits, cross-validation folds, models and bootstrap resampling.
- Preprocessing is fitted inside scikit-learn `Pipeline`s on training data only, so there is no leakage into validation or test data.
- `tests/` checks the join (one row per participant, duplicate IDs rejected), the cohort rules, the target definition, the absence of leakage variables, that the app's shared code reproduces the notebook's dataset exactly, and that every app page renders.

## Deploying the app (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Repository: this repo · Branch: `main` · Main file path: **`app/streamlit_app.py`**.
3. Under **Advanced settings**, choose **Python 3.12**, then deploy. Community Cloud installs `app/requirements.txt`.

## Licence

Code: [MIT](LICENSE). Data: U.S. federal public-use data from CDC/NCHS, used under the NCHS Data User Agreement.

> Educational project. The app is **not** a medical or diagnostic tool.
