# Predicting Student Exam Scores — Mini Report (Kaggle TPS S6E1)

## 1) Objective
Build a strong baseline regression model to predict **`exam_score`** for unseen students using a mix of numeric and categorical features.

- **Task:** Regression (continuous target)
- **Metric:** **RMSE** (lower is better)
- **Target:** `exam_score`

---

## 2) Dataset
This project uses the official Kaggle competition dataset:

- Competition page (overview): https://www.kaggle.com/competitions/playground-series-s6e1 :contentReference[oaicite:0]{index=0}  
- Data page (download train/test): https://www.kaggle.com/competitions/playground-series-s6e1/data :contentReference[oaicite:1]{index=1}  

**Files (Kaggle paths used in the notebook):**
- `/kaggle/input/playground-series-s6e1/train.csv`
- `/kaggle/input/playground-series-s6e1/test.csv`
- `/kaggle/input/playground-series-s6e1/sample_submission.csv`

**Dataset summary:**
- **Train:** 630,000 rows × 13 columns (12 features + target)
- **Test:** 270,000 rows × 12 columns
- **Missing values:** 0% (train/test)
- **Duplicates:** 0 duplicate rows, 0 duplicate IDs
- **Feature types:**
  - Numeric: `age`, `study_hours`, `class_attendance`, `sleep_hours`
  - Categorical: `gender`, `course`, `internet_access`, `sleep_quality`, `study_method`, `facility_rating`, `exam_difficulty`

**Target range:** approximately **20 → 100**, with noticeable boundary spikes (floor/ceiling artifacts typical of synthetic data).  
✅ Decision: **clip predictions** to the observed target range to improve robustness.

> Note: The competition dataset is provided by Kaggle and should be accessed via Kaggle (not redistributed in this GitHub repository). :contentReference[oaicite:2]{index=2}

---

## 3) EDA Summary (Decision-Ready Insights)
Key patterns observed during exploratory analysis:

### Strong drivers
- **`study_hours`** shows a strong monotonic relationship with `exam_score` (more study → higher score).
- **`sleep_quality`** shifts the distribution upward/downward (**good > average > poor**) with a consistent gap at nearly all study levels.
- **`facility_rating`** and **`study_method`** show meaningful separation in group means/medians.

### Moderate/weak drivers
- **`class_attendance`** has a moderate positive association with `exam_score`.
- **`sleep_hours`** has a weaker relationship than `sleep_quality` (quality carries more signal than quantity).

### Low-signal / near-neutral features
- **`age`** behaves like a discrete variable (few unique values) and shows very low linear correlation with the target.
- Some categories (`internet_access`, `exam_difficulty`, parts of `course`/`gender`) show small mean differences.

### Mixed-type relationships
- Numeric features are mostly weakly correlated with each other → each feature can add complementary information.
- Categorical features appear low-redundancy overall → keeping them is reasonable, especially with a model that handles categorical variables natively.

---

## 4) Modeling Approach

### Validation strategy
- **KFold Cross-Validation:** **6 folds**, shuffled with a fixed seed for reproducibility.
- Track fold RMSE and overall OOF RMSE (out-of-fold) to estimate generalization.

### Model choice
**CatBoostRegressor** was selected because:
- It handles **categorical features** effectively without fragile one-hot pipelines.
- It is strong on tabular data baselines with minimal preprocessing.
- It supports early stopping on a validation set.

### Training settings (high level)
- Loss/metric: **RMSE**
- Large number of iterations with **early stopping (300 rounds)** to prevent overfitting.
- Categorical columns cast to string + passed via `cat_features`.

### Post-processing
- **Prediction clipping:** predictions clipped to `[min(train_target), max(train_target)]` due to target boundary artifacts.

---

## 5) Results

### Results card
- **Public LB:** **8.70513** (**Rank 700 / 2457 teams**)
- **OOF RMSE:** **8.74391**
- **Fold RMSE:** **[8.73408, 8.73087, 8.73567, 8.74341, 8.75134, 8.76802]**
- **Best iterations (per fold):** approximately **6k–7.5k**
- **Training time:** approximately **~45 min / fold** (from logs)
- **Regularization:** **Early stopping (300 rounds)** used to prevent overfitting.

**Interpretation:**
- Fold scores are relatively consistent → the baseline is stable.
- The gap between OOF and Public LB is reasonable; the model generalizes well on the public split.

---

## 6) What Worked Well
- Clean validation setup (KFold) with stable fold performance.
- CatBoost’s native categorical handling reduces preprocessing risk.
- Clipping helps handle synthetic boundary effects.
- A strong baseline provides a solid starting point before trying complex methods.

---

## 7) Next Steps (Fast Improvements)
If iterating to improve LB quickly:

1. **Hyperparameter tuning (CatBoost)**
   - Try `l2_leaf_reg`, `bagging_temperature`, `subsample`, `rsm`, `min_data_in_leaf`.
   - Slightly smaller depth (e.g., 6–7) to reduce overfitting risk.

2. **Seed ensembling**
   - Train 2–5 models with different seeds and average predictions.

3. **Feature engineering (safe & minimal)**
   - Interaction: `study_hours × class_attendance`
   - Ratios: `study_hours / (sleep_hours + 1)`
   - Treat `age` as categorical (or bin it), since it has few discrete values.

4. **Robust CV**
   - Repeat KFold (e.g., 2× KFold) and average OOF for more stable evaluation.

---

## Links
- **Kaggle notebook (training + submission):** _add your link here_
- **GitHub repository (EDA/report/code):** _add your link here_

---

## Reproducibility Notes
- Fixed random seed where possible.
- Categorical features explicitly cast to string and passed to CatBoost via `cat_features`.
- Early stopping enabled to control overfitting.
- Predictions clipped to the observed target range.
