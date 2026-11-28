# Task 02 – Data Cleaning & Feature Engineering

**Devixo Solutions – Data Science Internship Program**

## Project description
Transforms a raw, real-world dataset into a clean, analysis-ready dataset and creates meaningful new features. Every preprocessing step is explained (what, why, result), descriptive statistics are shown before and after preprocessing, and the whole process is packaged as an automated Scikit-learn pipeline (bonus).

## Dataset
- **NYC taxi trips, March 2019** – 6,433 real trips × 14 columns (`taxis_raw.csv`). It is the public `taxis` example dataset distributed with the seaborn library, used exactly as downloaded (no errors were added).
- Problems found: dates stored as text, 186 missing cells (payment, zones, boroughs), 94 trips with 0 passengers, 62 impossible trips (zero distance/duration or > 80 mph), heavy right-skew and extreme outliers, text categories, features on different scales. No duplicates were found.

## What was done
| Requirement | Approach |
|---|---|
| Missing values | `payment` inferred from tip evidence; zones/boroughs → "Unknown"; 0 passengers → 1 |
| Duplicates | Exact + near-duplicate check (0 found) |
| Outliers | Detected with IQR and z-score; extreme top 1 % capped at the 99th percentile |
| Data types | pickup/dropoff → datetime; labels → category |
| Encoding | One-hot, ordinal, frequency encoding |
| Scaling | StandardScaler and MinMaxScaler |
| New features | 16 (duration, speed, hour, weekday, time of day, weekend, rush hour, fare per mile, tip %, tipped, toll, same borough, airport, other charges, distance band, group size) |
| Statistics before / after | In the notebook and PDF report |
| Bonus | `preprocessing.py` – Scikit-learn `Pipeline` + `ColumnTransformer`, saved as `taxi_preprocessing_pipeline.joblib` |

Result: 6,433 → 6,371 rows, 14 → 30 columns (42 model-ready columns after encoding), 186 → 0 missing cells.

## Repository structure
```
Data_Cleaning_Feature_Engineering.ipynb         Executed notebook (all steps + explanations)
preprocessing.py                                Reusable preprocessing pipeline (bonus)
taxis_raw.csv                                   Raw dataset
taxis_cleaned_engineered.csv                    Cleaned data + engineered features (unscaled)
taxis_model_ready.csv                           Encoded and scaled, ready for modelling
taxi_preprocessing_pipeline.joblib              Saved fitted pipeline
Data_Cleaning_Feature_Engineering_Report.pdf    PDF report
images/                                         Charts
results.json                                    Numbers used in the report
```

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter joblib
jupyter notebook Data_Cleaning_Feature_Engineering.ipynb   # Run All
```
Use the pipeline on new data:
```python
import pandas as pd
from preprocessing import prepare, build_pipeline
clean = prepare(pd.read_csv("taxis_raw.csv"))
X = build_pipeline().fit_transform(clean)
```
To load the saved pipeline with `joblib.load`, keep `preprocessing.py` in the same folder.

## Note on leakage
`tip`, `tip_pct` and `is_tipped` are derived from the tip and `total` includes it. Exclude them if the tip is later used as a prediction target.
