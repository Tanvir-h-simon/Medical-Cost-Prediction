# Medical Cost Prediction

Predicting individual medical insurance charges from age, BMI, smoking status and a few other attributes.

The focus of this project is the **data analysis**: finding the structure in the data with EDA and statistical tests, turning it into features, and then using it to explain why some models fail and others work. All preprocessing is written step by step with pandas and scikit-learn, without a `Pipeline`, so every step is visible in the notebooks.

**Best model: Random Forest**, with R² = 0.855 ± 0.027 and MAE = $2,038 ± 122 (5-fold cross-validation, in dollars). That is 29% lower MAE than Linear Regression.

---

## Key Findings

- **The data has three cost bands.** Non-smokers, smokers with BMI ≤ 30, and smokers with BMI > 30. Each band sits at its own cost level.
- **The bands are parallel.** Costs grow by about $260 to $285 per year of age in every band. Smoking and obesity shift the cost level up; they do not make costs grow faster with age.
- **Smoking and obesity are synergistic, not additive.** Together they cost about $19,400 more than the two effects added up.
- **Linear models hit a ceiling** (R² ≈ 0.78, MAE ≈ $2,900), because one formula cannot fit three separate groups. Tree models can split patients by *smoker?* and *BMI > 30?* first, and cut the MAE by 21% to 29%.
- **The remaining large errors are not fixable with this data.** They are mostly non-smokers with very high bills, whose cost driver (for example a medical condition) is not in the dataset.

![Three cost bands](outputs/three_bands.png)

---

## Dataset

**Source:** [Kaggle: Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

| Column | Type | Description |
|---|---|---|
| `age` | Numeric | Age of the primary beneficiary (18 to 64) |
| `sex` | Categorical | Male / Female |
| `bmi` | Numeric | Body mass index |
| `children` | Numeric | Number of dependants covered |
| `smoker` | Categorical | Yes / No |
| `region` | Categorical | Northeast / Northwest / Southeast / Southwest |
| `charges` | Numeric | Medical costs billed, in dollars (**target**) |

1,338 rows, no missing values. This is a regression problem.

---

## 1. Data Cleaning

- **Duplicates:** one exact duplicate row. I estimated the chance that two different people match on every column by coincidence (about 6 × 10⁻¹⁶), concluded it was entered twice, and removed it. 1,337 rows remain.
- **Outliers (IQR method):** 139 rows have charges above the upper fence, and 9 rows have BMI above 47.3. I checked who they are: 136 of the 139 high-charge rows are smokers, and the high-BMI rows are medically possible values. They are real patients, not errors, so **no rows were removed**.
- **Skewed target:** `charges` is strongly right-skewed (median $9,386, max $63,770). Instead of deleting the expensive patients, the models predict `log(charges)` and convert back with `exp()`.

---

## 2. Exploratory Data Analysis

**Univariate:** age is roughly uniform, BMI is roughly normal around 30, and 20% of patients are smokers. Sex and region are balanced.

**Bivariate and multivariate:** age vs charges shows three parallel bands. Colouring the points by smoker status, and then plotting BMI vs charges, shows what separates them: non-smokers form the lowest band, and smokers split into two bands at BMI 30.

### Segment analysis: the three bands in numbers

| Band | Share of patients | Median charges | Cost growth per year of age | Cost at age 20 |
|---|---:|---:|---:|---:|
| 1: Non-smokers | 79.5% | $7,346 | $267 | $3,257 |
| 2: Smokers, BMI ≤ 30 | 9.7% | $20,201 | $261 | $16,715 |
| 3: Smokers, BMI > 30 | 10.8% | $40,918 | $283 | $36,284 |

- Mean age is about the same in every band (38 to 39), so the gap is not caused by one band being older.
- The slopes (fitted with a straight line per band) are almost equal, but the levels are very different. The bands are three parallel lines.

### Smoking × obesity: additive or synergistic?

Comparing the mean charges of four groups (smoker or not, BMI above 30 or not):

| | Mean charges |
|---|---:|
| Non-smoker, BMI ≤ 30 (base) | $7,967 |
| Smoking alone adds | +$13,402 |
| Obesity alone adds (non-smokers) | +$899 |
| **Expected** if the effects simply added up | $22,268 |
| **Actual** smoker with BMI > 30 | $41,693 |

The real cost is about **$19,400 higher** than the additive estimate. Obesity barely matters for non-smokers, but for smokers it roughly doubles the cost. A linear model only adds effects, so this is the reason for the `smoker_bmi` interaction feature below.

---

## 3. Statistical Tests

Plots can show differences that happen by chance, so I tested each feature. Because `charges` is skewed, I used **rank-based tests** instead of tests that assume a normal distribution.

| Feature | Test | Result |
|---|---|---|
| smoker | Mann-Whitney U | Significant (p ≈ 6 × 10⁻¹³⁰). Median $34,456 vs $7,346 |
| age | Spearman | Significant, ρ = 0.53 |
| bmi | Spearman | Significant but weak on its own, ρ = 0.12 (its effect is mostly inside the smoker group) |
| children | Kruskal-Wallis | Significant (p ≈ 2 × 10⁻⁵), but the medians follow no clear pattern |
| sex | Mann-Whitney U | Not significant (p = 0.69) |
| region | Kruskal-Wallis | Not significant (p = 0.20) |

---

## 4. Feature Engineering and Preprocessing

| Feature | Formula | Why |
|---|---|---|
| `smoker_encoded`, `sex_encoded` | 0 / 1 | Binary label encoding |
| `region_*` | one-hot, first category dropped | No false order between regions, and avoids the dummy variable trap |
| `smoker_bmi` | `smoker × bmi` | Gives BMI its own effect for smokers (the synergy above) |
| `smoker_age` | `smoker × age` | Tests whether smokers have a steeper age slope. The segment analysis says no, and it adds little |
| `age_squared` | `age²` | Tests whether the age effect is curved (used from Polynomial Regression onwards) |

- **Train/test split:** 80/20 (1,069 / 268 patients), `random_state=42`.
- **Scaling:** `StandardScaler` on the continuous columns only, fitted on the training data only (no leakage). Binary columns are left as 0/1.
- **Target:** `log(charges)`.

---

## 5. Modelling

Each step in notebook 02 answers a question raised by the step before:

1. **Baseline** (`DummyRegressor`): predicts the same value for everyone. This is the score every model must beat (test MAE $9,315).
2. **Linear Regression:** a big improvement (test MAE $3,024), but the residual plot shows a curved pattern, so the model is systematically wrong for some groups. Colouring the predictions by band shows why: one formula cannot fit three bands.
3. **Polynomial Regression** (adds `age²`): tests whether the problem is a curved age effect. It is not. The residual pattern stays and the scores do not improve.
4. **Decision Tree:** with no depth limit it overfits (train R² 1.00, test R² 0.62). `max_depth = 5` was chosen with 5-fold cross-validation on the **training data only**. The pruned tree separates the bands and cuts test MAE to $2,098.
5. **Random Forest** (100 trees, bootstrap sampling and random feature selection): more stable than one tree, test MAE $1,961.
6. **Gradient Boosting:** `max_depth` and `learning_rate` tuned with cross-validation on the training data. Performs the same as Random Forest.

**Feature importance** (Random Forest): `smoker_bmi`, `age` and `age_squared` rank highest, followed by the smoker features. Sex and region are close to zero, which matches the statistical tests.

---

## 6. Model Selection

### Test set (one 80/20 split)

| Model | Test R² (log) | Test R² ($) | RMSE ($) | MAE ($) |
|---|---:|---:|---:|---:|
| Baseline (no features) | -0.002 | -0.158 | 14,588 | 9,315 |
| Linear Regression | 0.871 | 0.813 | 5,859 | 3,024 |
| Polynomial Regression | 0.874 | 0.798 | 6,087 | 3,083 |
| Decision Tree (depth=5) | 0.864 | 0.897 | 4,343 | 2,098 |
| **Random Forest** | **0.878** | **0.898** | **4,340** | **1,961** |
| Gradient Boosting | 0.884 | 0.898 | 4,330 | 2,024 |

![Test MAE and RMSE by model](outputs/model_comparison.png)

### 5-fold cross-validation (mean ± std, in dollars)

One test set of 268 patients is too small to choose between close models, so every model is also evaluated with 5-fold cross-validation. The loop is written by hand: inside each fold, the target is log-transformed and the scaler is fitted on the training part only.

| Model | R² ($) | MAE ($) |
|---|---:|---:|
| Linear Regression | 0.780 ± 0.040 | 2,884 ± 207 |
| Polynomial Regression | 0.778 ± 0.038 | 2,896 ± 227 |
| Decision Tree (depth=5) | 0.847 ± 0.034 | 2,268 ± 182 |
| **Random Forest** | **0.855 ± 0.027** | **2,038 ± 122** |
| Gradient Boosting | 0.855 ± 0.026 | 2,060 ± 105 |

- The gap between linear and tree models (about $850 MAE) is much larger than the standard deviations, so it is real.
- Random Forest and Gradient Boosting are tied (same R², $22 apart in MAE). I chose **Random Forest**: lowest MAE and simpler to explain.

### Random Forest solves the three-band problem

The same test patients, coloured by band as in the plot at the top. Linear Regression spreads the smoker bands (orange and red) far from the diagonal, over-predicting some by more than $30,000. Random Forest puts all three bands close to the line. The points still far below it are mostly non-smokers with unusually high bills (see the error analysis).

![Actual vs predicted, Linear Regression vs Random Forest](outputs/actual_vs_predicted.png)

### Why R² (log) barely moves while MAE drops

On the test set, R² on `log(charges)` only goes from 0.871 (Linear) to 0.878 (Random Forest), while MAE drops from $3,024 to $1,961.

- R² is built from squared errors, so it is dominated by the largest misses. These are mostly the expensive smokers, and they are exactly what the trees fix.
- On the log scale, a $20,000 miss on a $50,000 patient becomes a small number, so R² (log) hides those errors.
- Measured in dollars, R² rises clearly, from **0.813 to 0.898**.

---

## 7. Error Analysis

Looking at the test patients with the largest Random Forest errors:

- **All 20 of the largest errors are under-predictions.** The model never badly over-charges anyone.
- **15 of the 20 are non-smokers.** For example, a 45-year-old non-smoker with BMI 27.6 was billed $28,340, but the model predicted $8,220.
- Their high cost most likely comes from something not in the data, such as a chronic illness or an accident. This is a limit of the dataset, not of the model.

---

## Project Structure

```
medical-cost-prediction/
├── data/
│   ├── insurance.csv                              # Raw dataset
│   └── insurance_processed.csv                    # Output of notebook 01
├── notebooks/
│   ├── 01. EDA and Feature Engineering.ipynb      # Cleaning, EDA, segment analysis, statistical tests, features
│   └── 02. Model Training and Evaluation.ipynb    # Baseline, 5 models, tuning, model selection, error analysis
├── outputs/                                       # Plots used in this README
├── requirements.txt
└── README.md
```

---

## How to Run

1. Clone the repository.
2. Install the dependencies (Python 3.11 or newer):
   ```bash
   pip install -r requirements.txt
   ```
3. Start Jupyter:
   ```bash
   jupyter notebook notebooks/
   ```
4. Run `01. EDA and Feature Engineering.ipynb` first (it saves the processed data), then `02. Model Training and Evaluation.ipynb`.

---

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, seaborn, Jupyter
