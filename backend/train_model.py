"""
backend/train_model.py
Upgraded training script with institutional features and realistic data distribution.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ───────────────────────────────────────────────────────────────────────
# 1. GENERATE INSTITUTIONAL DATASET
# ───────────────────────────────────────────────────────────────────────
np.random.seed(42)
N = 2500

# Metadata Generation
departments = ["Computer Science", "Information Technology", "Electronics", "Mechanical", "Civil"]
years = ["2021", "2022", "2023", "2024"]

student_ids = []
student_depts = []
academic_years = []

dept_codes = {"Computer Science": "CS", "Information Technology": "IT", "Electronics": "EC", "Mechanical": "ME", "Civil": "CE"}

for i in range(N):
    dept = np.random.choice(departments)
    year = np.random.choice(years)
    student_ids.append(f"{year}{dept_codes[dept]}{str(i+1).zfill(3)}")
    student_depts.append(dept)
    academic_years.append(f"{year}-{(int(year)%100)+1}")

# Academic Feature Generation (Realistic Institutional Ranges)
attendance_percentage = np.round(np.random.uniform(45, 98, N), 1)
internal_marks = np.round(np.random.uniform(10, 30, N), 1)
assignment_average = np.round(np.random.uniform(35, 95, N), 1)
quiz_average = np.round(np.random.uniform(35, 95, N), 1)
lab_performance_score = np.round(np.random.uniform(40, 100, N), 1)
project_score = np.round(np.random.uniform(40, 100, N), 1)
previous_semester_gpa = np.round(np.random.uniform(4.5, 9.8, N), 2)
cumulative_gpa = np.round(np.random.uniform(4.5, 9.8, N), 2)

# Backlogs: 0–4 (Majority 0)
backlogs_count = np.random.choice([0, 1, 2, 3, 4], N, p=[0.75, 0.12, 0.07, 0.04, 0.02])

study_hours_per_week = np.round(np.random.uniform(5, 45, N), 1)
LMS_login_frequency = np.random.randint(5, 80, N)
class_participation_score = np.round(np.random.uniform(2, 10, N), 1)
mock_test_average = np.round(np.random.uniform(30, 95, N), 1)
practical_attendance_pct = np.round(np.random.uniform(55, 100, N), 1)
extracurricular_level = np.random.choice(["Low", "Medium", "High"], N, p=[0.4, 0.4, 0.2])

# ── Realistic Performance Logic ──
score = (
    0.25 * (attendance_percentage / 100) +
    0.15 * (internal_marks / 30) +
    0.05 * (assignment_average / 100) +
    0.10 * (lab_performance_score / 100) +
    0.10 * (project_score / 100) +
    0.20 * (cumulative_gpa / 10) +
    0.05 * (study_hours_per_week / 45) +
    0.10 * (mock_test_average / 100)
)

# Penalties
score -= (backlogs_count * 0.08)

# Risk Correlation
risk_level = np.full(N, "Low", dtype=object)

# High Risk: Low GPA + Low Attendance + Backlogs
# Bias some randomness so it's not perfect
high_mask = (cumulative_gpa < 5.8) & (attendance_percentage < 65) & (backlogs_count >= 1)
risk_level[high_mask] = "High"
score[high_mask] -= 0.15

# Medium Risk: Moderate features
medium_mask = ((backlogs_count >= 1) | (cumulative_gpa < 7.2)) & (risk_level != "High")
risk_level[medium_mask] = "Medium"

# Consistency adjustments (Avoid perfect separability)
score = np.clip(score + np.random.normal(0, 0.05, N), 0, 1)

# Pass/Fail Threshold Tuner for 82%-88% Pass Rate
threshold = 0.42
final_result = np.where(score >= threshold, "Pass", "Fail")
pass_rate = (final_result == "Pass").mean()

# Binary search-style tuning for the pass rate
for _ in range(20):
    if pass_rate < 0.82:
        threshold -= 0.005
    elif pass_rate > 0.88:
        threshold += 0.005
    else:
        break
    final_result = np.where(score >= threshold, "Pass", "Fail")
    pass_rate = (final_result == "Pass").mean()

# Refine Risk based on final score and realistic patterns
# Low Risk -> High GPA + High Attendance
risk_level[(score > 0.72) & (attendance_percentage > 75)] = "Low"
# High Risk -> High Backlogs or very low Score
risk_level[(score < 0.35) | (backlogs_count >= 3)] = "High"
# Medium Risk for the rest if not Low
risk_level[(risk_level == "Low") & (score < 0.55)] = "Medium"
risk_level[(risk_level == "High") & (score > 0.45)] = "Medium"

df = pd.DataFrame({
    "student_id": student_ids,
    "department": student_depts,
    "academic_year": academic_years,
    "attendance_percentage": attendance_percentage,
    "internal_marks": internal_marks,
    "assignment_average": assignment_average,
    "quiz_average": quiz_average,
    "lab_performance_score": lab_performance_score,
    "project_score": project_score,
    "previous_semester_gpa": previous_semester_gpa,
    "cumulative_gpa": cumulative_gpa,
    "backlogs_count": backlogs_count,
    "study_hours_per_week": study_hours_per_week,
    "LMS_login_frequency": LMS_login_frequency,
    "class_participation_score": class_participation_score,
    "mock_test_average": mock_test_average,
    "practical_attendance_percentage": practical_attendance_pct,
    "extracurricular_involvement_level": extracurricular_level,
    "final_result": final_result,
    "risk_level": risk_level
})

os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/institutional_student_data.csv", index=False)
print(f"✅ Institutional dataset generated: {df.shape[0]} rows")
print(f"   Pass Rate: {(final_result == 'Pass').mean()*100:.1f}%")

# ───────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ───────────────────────────────────────────────────────────────────────
# Prepare for training (dropping non-predictive descriptors)
X_train_full = df.drop(["final_result", "risk_level"], axis=1)
X = X_train_full.drop(["student_id", "department", "academic_year"], axis=1)
y = df["final_result"]

# Encoding
le_extra = LabelEncoder()
X["extracurricular_involvement_level"] = le_extra.fit_transform(X["extracurricular_involvement_level"])

target_le = LabelEncoder()
y_encoded = target_le.fit_transform(y)

risk_le = LabelEncoder()
df["risk_level_encoded"] = risk_le.fit_transform(df["risk_level"])

feature_names = list(X.columns)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# ───────────────────────────────────────────────────────────────────────
# 3. MODEL TRAINING & TUNING
# ───────────────────────────────────────────────────────────────────────
print("\n--- Training Ensemble Models ---")

models_to_tune = {
    "Random Forest": (RandomForestClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None]
    }),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1]
    }),
    "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=42), {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1]
    }),
    "Extra Trees": (ExtraTreesClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None]
    })
}

best_estimators = []
model_results = {}

for name, (model, params) in models_to_tune.items():
    print(f"Tuning {name}...")
    gs = GridSearchCV(model, params, cv=5, n_jobs=-1, scoring='accuracy')
    gs.fit(X_train, y_train)
    best_model = gs.best_estimator_
    best_estimators.append((name.lower().replace(" ", "_"), best_model))
    
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    model_results[name] = acc
    print(f"  Accuracy: {acc:.4f}")

# Stacking Classifier
print("\nTraining Stacking Classifier...")
stacking_model = StackingClassifier(
    estimators=best_estimators,
    final_estimator=LogisticRegression(),
    cv=5
)
stacking_model.fit(X_train, y_train)

y_pred_stack = stacking_model.predict(X_test)
y_proba_stack = stacking_model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred_stack),
    "Precision": precision_score(y_test, y_pred_stack),
    "Recall": recall_score(y_test, y_pred_stack),
    "F1 Score": f1_score(y_test, y_pred_stack),
    "ROC AUC": roc_auc_score(y_test, y_proba_stack)
}

print("\nStacking Classifier Metrics:")
for m, v in metrics.items():
    print(f"  {m}: {v:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_stack).tolist()

# ───────────────────────────────────────────────────────────────────────
# 4. SAVE MODELS & DASHBOARD DATA
# ───────────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

bundle = {
    "model": stacking_model,
    "scaler": scaler,
    "feature_names": feature_names,
    "le_extra": le_extra,
    "target_le": target_le,
    "risk_le": risk_le
}
joblib.dump(bundle, "models/stacked_model.pkl")

# Feature Importance
rf_idx = [i for i, x in enumerate(best_estimators) if x[0] == "random_forest"][0]
fi = best_estimators[rf_idx][1].feature_importances_
fi_dict = dict(zip(feature_names, fi.tolist()))
fi_sorted = dict(sorted(fi_dict.items(), key=lambda x: x[1], reverse=True))

# Dashboard data
dashboard_data = {
    "model_performance": metrics,
    "model_comparison": model_results,
    "feature_importance": fi_sorted,
    "confusion_matrix": cm,
    "stats": {
        "total_students": int(N),
        "pass_rate": float((df["final_result"] == "Pass").mean() * 100),
        "risk_dist": {
            "High": int((df["risk_level"] == "High").sum()),
            "Medium": int((df["risk_level"] == "Medium").sum()),
            "Low": int((df["risk_level"] == "Low").sum())
        }
    }
}

with open("models/dashboard_data.json", "w") as f:
    json.dump(dashboard_data, f, indent=4)

print("\n✅ All models and institutional data saved to models/")
