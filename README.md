# Medical Cost Prediction

A machine learning project that predicts individual medical insurance charges based on personal attributes. Built as a learning exercise to understand how different regression models behave on real-world structured data — not just which model wins, but *why*.

---

## Purpose

This project is primarily for **learning purposes**. The goal is not just to get a good accuracy score, but to understand:

- Why some models fail on certain data structures
- How to read residual plots and what they tell you
- Why regularization (Ridge, Lasso, Elastic Net) does not always help
- Why tree-based models fundamentally solve problems that linear models cannot
- How to choose between models based on the data, not just the numbers

Each model in this notebook is accompanied by a plain-English explanation of what it does, why it was chosen, and what the results actually mean.

---

## Dataset

**Source:** [Kaggle — Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Age of the primary beneficiary |
| `sex` | Categorical | Male / Female |
| `bmi` | Numeric | Body mass index |
| `children` | Numeric | Number of dependants covered |
| `smoker` | Categorical | Yes / No |
| `region` | Categorical | Northeast / Northwest / Southeast / Southwest |
| `charges` | Numeric | Individual medical costs billed (target) |

- **Rows:** 1,338
- **Target:** `charges` (continuous — regression problem)

---

## Key Finding

The dataset has a **three-band structure** that drives everything:

```
Band 1: Non-smokers            → low, predictable costs
Band 2: Smokers with BMI ≤ 30  → medium-high costs
Band 3: Smokers with BMI > 30  → very high costs, steep age slope
```

Every linear model (including regularized ones) hits a ceiling around **Test R² ≈ 0.87** because they fit one surface through all three groups. Tree-based models break through by routing each patient down a different prediction path.

---

## Models Implemented

| # | Model | Test R² | MAE ($) | MAE % | Notes |
|---|---|---:|---:|---:|---|
| 1 | Linear Regression | ~0.87 | ~4,188 | ~29% | Baseline |
| 2 | Polynomial Regression | ~0.87 | ~3,082 | ~21% | Added age² |
| 3 | Ridge Regression (L2) | ~0.87 | ~3,082 | ~21% | Regularization |
| 4 | Lasso Regression (L1) | ~0.87 | ~3,082 | ~21% | Feature selection |
| 5 | Elastic Net (L1 + L2) | ~0.87 | ~3,082 | ~21% | Ridge + Lasso combined |
| 6 | Decision Tree | ~0.86 | ~2,097 | ~14% | First structural breakthrough |
| 7 | Random Forest | ~0.88 | ~1,960 | ~13% | Ensemble average. Generalizes the tree splits. |

---

## Best Performing Model: 

<img width="1589" height="592" alt="image" src="https://github.com/user-attachments/assets/6de5c59a-66d9-4233-9951-5afbdf76f156" />

---

## Feature Engineering

Several features were added beyond the raw dataset to help models learn the three-band structure:

| Feature | Formula | Why |
|---|---|---|
| `smoker_encoded` | 0 or 1 | Label encode smoker for numeric models |
| `smoker_bmi` | `smoker × bmi` | Captures the BMI > 30 threshold for smokers |
| `smoker_age` | `smoker × age` | Captures the steeper age slope for smokers |
| `age_sq` | `age²` | Captures the non-linear cost increase with age |

---

## Project Structure

```
medical-cost/
├── data/
│   └── insurance.csv          # Raw dataset
├── notebooks/
│   └── Medical Cost.ipynb     # Full analysis notebook
├── outputs/                   # Saved plots and exports
└── README.md
```

---

## How to Run

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```
3. Open the notebook:
   ```bash
   jupyter notebook notebooks/Medical\ Cost.ipynb
   ```
4. Run all cells from top to bottom

---

## What You Will Learn From This Notebook

- **Data exploration** — understanding distributions, class imbalance, and outlier decisions
- **Feature engineering** — creating interaction terms that encode domain knowledge
- **Preprocessing** — StandardScaler, train/test split, avoiding data leakage
- **Linear models** — why they plateau and what the residual arc means
- **Regularization** — Ridge, Lasso, Elastic Net — when they help and when they don't
- **Decision Trees** — how they split the three bands, and why they overfit without pruning
- **Random Forest** — how ensemble averaging solves what a single tree cannot
- **Model comparison** — reading R², RMSE, MAE, and residual plots together

---

## Tech Stack

- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
---

*This project is built for learning, not production. The focus is on understanding model behaviour, not optimizing a deployment pipeline.*
