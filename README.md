# EV Range Anxiety and Adoption Prediction

[![CI](https://github.com/yoav-es/ml_pipeline_for_ev_range_anxiety/actions/workflows/ci.yml/badge.svg)](https://github.com/yoav-es/ml_pipeline_for_ev_range_anxiety/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A machine learning pipeline that predicts whether a person will buy an electric vehicle (`will_buy_ev`) from demographics, commute distance, charging access, range anxiety and environmental concern.

## Research question

How do **range anxiety** and **daily commute distance** relate to the likelihood of buying an EV?

## Results

Test set, 20% of ~10,000 rows. About 17% of people say "Yes", so the models are tuned for F1, not accuracy.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Always "No" (baseline) | 0.826 | – | 0.000 | 0.000 | 0.500 |
| **Logistic Regression** (RFE, 4 features) | 0.773 | 0.411 | 0.708 | **0.520** | **0.837** |
| Random Forest | 0.787 | 0.422 | 0.604 | 0.497 | 0.823 |
| K-Nearest Neighbors | 0.694 | 0.314 | 0.641 | 0.421 | 0.698 |
| XGBoost | 0.729 | 0.368 | 0.776 | 0.499 | 0.823 |

- **Range anxiety matters a lot.** Adoption falls from 19.7% (Low) to 6.4% (Medium) to 0.6% (High).
- **Commute distance barely matters.** Adoption stays between 16% and 19% across commute bands, and feature selection drops it.
- **The simplest model wins.** Logistic regression on 4 features (range anxiety, environmental concern, income) matches or beats the tree models, so the signal is close to linear.

### Limitations

The dataset turned out to be a poor fit for the question. Four very different models all stop at about F1 0.5 / AUC 0.84, most columns carry no signal, and the effects look synthetic (commute distance, which should drive range anxiety, is unrelated to the outcome). It works for practising an ML pipeline, but answering the question for real would need survey data. The notebook ends with the full discussion.

## How it works

1. **EDA**: normalise column names, check missing values, filter z-score outliers (|z| > 3), plot distributions.
2. **Preprocessing**: a `ColumnTransformer` with imputation, one-hot encoding and scaling, inside each pipeline so nothing leaks from the test set.
3. **Models**: Logistic Regression, Random Forest, KNN and XGBoost, with RFE feature selection and grid or randomized search (5-fold CV, F1).
4. **Threshold tuning**: the decision threshold is picked from out-of-fold predictions on the training set.
5. **Evaluation**: accuracy, precision, recall, F1, ROC AUC and confusion matrices on the held-out test set, against a majority-class baseline.

## Project structure

```
ml_pipeline.ipynb   End-to-end notebook: EDA, training, results and conclusions
src/
  data_utils.py     Distribution plots and z-score outlier filtering
  ml_utils.py       Pipeline building, training, threshold tuning, evaluation
data/               Local dataset (not committed; see Data)
requirements.txt    Pinned dependencies
changelog.md        Project history
```

## Data

The notebook reads `data/ev_adoption.csv`. The dataset is **proprietary**, so `data/` and CSV files are gitignored. Put your own copy there before running.

Expected columns include `age`, `gender`, `annual_income_usd`, `city_type`, `daily_commute_km`, `home_charging_possible`, `charging_stations_near_home`, `charging_stations_near_work`, `environmental_concern_level`, `range_anxiety_level` and the target `will_buy_ev`.

## Running it

```bash
git clone https://github.com/yoav-es/ml_pipeline_for_ev_range_anxiety.git
cd ml_pipeline_for_ev_range_anxiety
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook ml_pipeline.ipynb
```

Run from the project root so `data/` and `src/` resolve. A full run takes about 7 minutes on a laptop CPU.

### Intel GPU (optional)

Training runs on the CPU by default. `set_gpu_enabled(True)` in the notebook's first code cell tries Intel GPU offload through `scikit-learn-intelex` and falls back to the CPU if it fails. Only scikit-learn estimators are affected, and on a dataset this small the CPU is fast enough.

## License

MIT. See [LICENSE](LICENSE).
