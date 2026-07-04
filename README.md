# Kepler Exoplanet Classification

Classifies Kepler Objects of Interest (KOIs) by disposition — CONFIRMED, FALSE POSITIVE, or CANDIDATE — using NASA's Kepler cumulative dataset.

**Data:** `cumulative.csv` — NASA Kepler cumulative KOI table
**Target:** `koi_disposition`
**Type:** Multi-class classification

---

## Approach

- Maps `koi_disposition` to numeric classes (CONFIRMED=1, FALSE POSITIVE=0, CANDIDATE=2)
- Engineers physics-informed features: `snr_depth`, `period_duration_ratio`, `impact_depth`, `stellar_density`, `temp_radius`, `log_period`
- Scales features in a `Pipeline` with `StandardScaler`
- Trains and compares 6 classifiers: Logistic Regression, KNN, Random Forest, Extra Trees, Gradient Boosting, AdaBoost
- Reports accuracy, confusion matrix, and classification report

---

## Outputs

Reference result plots: `final ass.png`, `final ass 2.png`, `final ass 3.png`.

---

## How to run

```bash
pip install -r requirements.txt
python final_ass.py
```
