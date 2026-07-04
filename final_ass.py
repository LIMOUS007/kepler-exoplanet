import numpy as np 
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv("cumulative.csv")
y = df["koi_disposition"]
y = y.map({"CONFIRMED": 1, "FALSE POSITIVE": 0, "CANDIDATE": 2})
df["snr_depth"] = df["koi_model_snr"] * df["koi_depth"]
df["period_duration_ratio"] = df["koi_period"] / (df["koi_duration"] + 1)
df["impact_depth"] = df["koi_impact"] * df["koi_depth"]
df["stellar_density"] = df["koi_slogg"] / (df["koi_srad"] + 1)
df["temp_radius"] = df["koi_steff"] * df["koi_srad"]
df["log_period"] = np.log(df["koi_period"] + 1)
df["log_depth"] = np.log(df["koi_depth"] + 1)
df["log_snr"] = np.log(df["koi_model_snr"] + 1)
df["period_snr"] = df["koi_period"] * df["koi_model_snr"]
df["temp_snr"] = df["koi_steff"] * df["koi_model_snr"]
df["depth_snr_ratio"] = df["koi_depth"] / (df["koi_model_snr"] + 1)
df["duration_period_ratio"] = df["koi_duration"] / (df["koi_period"] + 1)
df["radius_temp_ratio"] = df["koi_srad"] / (df["koi_steff"] + 1)
df["impact_snr"] = df["koi_impact"] * df["koi_model_snr"]
df["period_bin"] = pd.cut(df["koi_period"], bins=5, labels=False)
df["snr_bin"] = pd.cut(df["koi_model_snr"], bins=5, labels=False)
df["log_duration"] = np.log(df["koi_duration"] + 1)
df["log_teq"] = np.log(df["koi_teq"] + 1)
df = df.drop(["rowid", "kepid", "kepoi_name", "kepler_name", "koi_tce_delivname", "koi_score", "koi_pdisposition", "koi_disposition", "koi_period_err1", "koi_period_err2", "koi_time0bk_err1", "koi_time0bk_err2", "ra", "koi_model_snr", "dec"], axis = 1)
df = df.fillna(df.median())
x_train, x_test, y_train, y_test = train_test_split(df, y, test_size = 0.2, random_state = 42, stratify = y)
models = {
    "Logistic (Stronger Reg)": Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, C=0.3, class_weight="balanced"))]),
    "KNN": Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "Extra Trees": ExtraTreesClassifier()
}
print(f"{'Model':<20} | {'Accuracy':<10}")
print("-" * 35)
for name, model in models.items():
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name:<20} | {acc:<10.4f}")
    print(f"\nConfusion Matrix for {name}:")
    print(confusion_matrix(y_test, preds))
    print(f"\nClassification Report for {name}:")
    print(classification_report(y_test, preds))
    print("-" * 50)
