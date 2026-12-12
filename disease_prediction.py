# CodeAlpha ML Internship - Task 4: Disease Prediction from Medical Data
# Dataset: Breast Cancer Wisconsin (comes built-in with scikit-learn)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

try:
    from xgboost import XGBClassifier
    has_xgb = True
except ImportError:
    has_xgb = False

# 1. load data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target   # 0 = malignant, 1 = benign
print("Shape:", X.shape)
print("Missing values:", X.isnull().sum().sum())
print("Class counts:", np.bincount(y))

# 2. train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. models (scaling inside pipeline for LR and SVM)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
if has_xgb:
    models["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.1,
                                      eval_metric="logloss", random_state=42)

# 4. train and compare
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })

res_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
print("\nModel comparison:")
print(res_df.round(4))

# 5. best model details
best_name = res_df.loc[0, "Model"]
best_model = models[best_name]
best_pred = best_model.predict(X_test)
print("\nBest model:", best_name)
print(classification_report(y_test, best_pred, target_names=data.target_names))

cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(4, 4))
plt.imshow(cm, cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.xticks([0, 1], data.target_names)
plt.yticks([0, 1], data.target_names)
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 6. feature importance (only for tree models)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
imp.plot(kind="barh", figsize=(6, 4), title="Top 10 important features (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()
