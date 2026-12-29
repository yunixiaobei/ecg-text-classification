# -*- coding: utf-8 -*-
"""优化后 KNN（k=5, distance, p=2）在测试集上的一次性评估"""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, RES_DIR = ROOT / "dataset", ROOT / "results"


def load_ucr(p):
    a = np.loadtxt(p)
    return a[:, 1:], a[:, 0].astype(int)


X_train, y_train = load_ucr(DATA_DIR / "ECG5000_TRAIN.txt")
X_test, y_test = load_ucr(DATA_DIR / "ECG5000_TEST.txt")

SCORING = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
           "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}
pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
grid = {"knn__n_neighbors": [3, 5, 7, 9, 11, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["minkowski"], "knn__p": [1, 2]}
gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="f1_macro",
                  cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=1)
gs.fit(X_train, y_train)
print("best_params_:", gs.best_params_, "| best CV macro-F1: %.4f" % gs.best_score_)

best_knn = gs.best_estimator_
y_pred = best_knn.predict(X_test)

test_results = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
    "Macro-F1": f1_score(y_test, y_pred, average="macro"),
    "Weighted-F1": f1_score(y_test, y_pred, average="weighted"),
}
print("\n========== 优化后 KNN 测试集结果 ==========")
for k, v in test_results.items():
    print(f"{k}: {v:.4f}")

print("\n========== 分类报告 ==========")
print(classification_report(y_test, y_pred, labels=[1, 2, 3, 4, 5],
                            zero_division=0, digits=4))

cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5])
print("========== 混淆矩阵（行=真实, 列=预测） ==========")
print(pd.DataFrame(cm, index=[f"真实{c}" for c in [1, 2, 3, 4, 5]],
                   columns=[f"预测{c}" for c in [1, 2, 3, 4, 5]]).to_string())

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3, 4, 5])
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(cmap="Blues", values_format="d", ax=ax)
ax.set_title("Optimized KNN (k=5, distance, p=2) - Test Set")
fig.tight_layout()
fig.savefig(RES_DIR / "knn_optimized_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close(fig)
pd.DataFrame([test_results]).to_csv(RES_DIR / "knn_optimized_test_metrics.csv",
                                    index=False, encoding="utf-8-sig")

# 逐类 recall 单独存一份，便于与基线对比
rep = classification_report(y_test, y_pred, labels=[1, 2, 3, 4, 5],
                            zero_division=0, output_dict=True)
per_class = pd.DataFrame({
    "class": [1, 2, 3, 4, 5],
    "precision": [rep[str(c)]["precision"] for c in [1, 2, 3, 4, 5]],
    "recall": [rep[str(c)]["recall"] for c in [1, 2, 3, 4, 5]],
    "f1": [rep[str(c)]["f1-score"] for c in [1, 2, 3, 4, 5]],
    "support": [rep[str(c)]["support"] for c in [1, 2, 3, 4, 5]],
})
per_class.to_csv(RES_DIR / "knn_optimized_per_class.csv", index=False, encoding="utf-8-sig")
print("\n========== 逐类指标 ==========")
print(per_class.round(4).to_string(index=False))
print("\n已保存: knn_optimized_confusion_matrix.png / knn_optimized_test_metrics.csv / knn_optimized_per_class.csv")
