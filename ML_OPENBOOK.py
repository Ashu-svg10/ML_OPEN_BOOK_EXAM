# loan_default_fast_pipeline.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Load dataset
df = pd.read_csv("loan_data.csv")

id_col = "id"
target_col = "loan_paid_back"

X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Identify numeric and categorical columns
numeric_cols = [c for c in X.columns if c not in [id_col] and X[c].dtype.kind in "fi"]
categorical_cols = [c for c in X.columns if c not in numeric_cols and c != id_col]

# Preprocessing blocks
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ],
    remainder="drop"
)

# Fast model (no tuning)
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced_subsample"
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("clf", clf)
])

# Train model
pipeline.fit(X_train.drop(columns=[id_col]), y_train)

# Predict probabilities
y_proba = pipeline.predict_proba(X_test.drop(columns=[id_col]))[:, 1]

# Overall AUC
overall_auc = roc_auc_score(y_test, y_proba)
print("Overall Test AUC:", overall_auc)

# Save predictions
pred_df = pd.DataFrame({
    id_col: X_test[id_col],
    "pred_proba": y_proba,
    target_col: y_test
})
pred_df.to_csv("test_predictions_fast.csv", index=False)
print("Saved predictions to test_predictions_fast.csv")

# Subgroup AUC helper
def subgroup_auc(df_part, col, y_true, y_prob):
    data = pd.DataFrame({col: df_part[col], "y": y_true, "p": y_prob})
    results = {}
    for val, grp in data.groupby(col):
        if grp["y"].nunique() < 2:
            results[val] = np.nan
        else:
            results[val] = roc_auc_score(grp["y"], grp["p"])
    return results

# Education-level subgroup
if "education_level" in X_test.columns:
    edu_auc = subgroup_auc(X_test, "education_level", y_test, y_proba)
    print("\nAUC by education_level:")
    print(pd.Series(edu_auc).dropna().sort_values(ascending=False))

# Loan purpose subgroup (top 3 & bottom 3)
if "loan_purpose" in X_test.columns:
    pur_auc = subgroup_auc(X_test, "loan_purpose", y_test, y_proba)
    pur_series = pd.Series(pur_auc).dropna().sort_values(ascending=False)

    print("\nAUC by loan_purpose:")
    print(pur_series)

    print("\nTop 3 loan_purpose:")
    print(pur_series.head(3))

    print("\nBottom 3 loan_purpose:")
    print(pur_series.tail(3))


# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

