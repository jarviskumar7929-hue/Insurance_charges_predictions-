# Insurance Charges Prediction

A supervised machine learning project that predicts medical insurance charges with **Linear Regression**, built in Google Colab.

## Dataset

`insurance.csv` has 1,338 rows and 7 columns, with no missing values.

| Column | Description |
|---|---|
| `age` | Age of the person |
| `sex` | male / female |
| `bmi` | Body mass index |
| `children` | Number of children |
| `smoker` | yes / no |
| `region` | northeast, northwest, southeast, southwest |
| `charges` | Insurance charges (**target**) |

## Workflow

1. **Exploratory data analysis:** histograms, count plots, box plots and a correlation heatmap.
2. **Cleaning:** removed 1 duplicate row (1,337 rows left).
3. **Encoding:** mapped `sex` and `smoker` to 0/1, and one-hot encoded `region`.
4. **Feature engineering:** created BMI categories (Underweight, Normal, Overweight, Obese).
5. **Scaling:** standardized `age`, `bmi` and `children` with `StandardScaler`.
6. **Feature selection:** used Pearson correlation and the Chi-square test.
7. **Modelling:** 80/20 train-test split (`random_state=42`), then `LinearRegression`.

**Final features:** `age`, `is_female`, `bmi`, `children`, `is_smoker`, `region_southeast`, `region_northwest`, `bmi_category_Obese`

## Results

| Metric (test set) | Score |
|---|---|
| R² | about 0.80 |
| Adjusted R² | 0.798 |

Smoking status has the strongest correlation with charges (0.79), followed by age (0.30) and the Obese BMI category (0.20).

## How to Run

**Google Colab**

1. Open `Insurance.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload `insurance.csv` using the Files panel.
3. Select **Runtime > Run all**.

**Local machine**

```bash
pip install -r requirements.txt
jupyter notebook Insurance.ipynb
```

Keep `insurance.csv` in the same folder as the notebook.

## Tech Stack

Python, NumPy, pandas, Matplotlib, Seaborn, SciPy, scikit-learn

## Future Improvements

- Split the data before scaling and feature selection, to avoid data leakage.
- Keep decimal values of `bmi` and `charges` (they are currently converted to integers).
- Report MAE and RMSE.
- Compare with Random Forest and Gradient Boosting.
