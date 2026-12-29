# -*- coding: utf-8 -*-
"""KNN GridSearchCV（仅用训练集），结果落盘到 results/knn_grid_search.csv"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 80)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(exist_ok=True)


def load_ucr(path):
    arr = np.loadtxt(path)
    return arr[:, 1:], arr[:, 0].astype(int)


X_train, y_train = load_ucr(DATA_DIR / "ECG5000_TRAIN.txt")
X_test, y_test = load_ucr(DATA_DIR / "ECG5000_TEST.txt")
print("训练集:", X_train.shape, "测试集:", X_test.shape)
print("训练集类别分布:", dict(zip(*np.unique(y_train, return_counts=True))))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
}

pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["minkowski"],
    "knn__p": [1, 2],
}

gs = GridSearchCV(
    estimator=pipe, param_grid=param_grid, scoring=SCORING,
    refit="f1_macro", cv=cv, return_train_score=True, n_jobs=1, verbose=0,
)
gs.fit(X_train, y_train)

print("=" * 78)
print("最佳参数:", gs.best_params_)
print("最佳 CV Macro-F1: %.4f" % gs.best_score_)
print("=" * 78)

res = pd.DataFrame(gs.cv_results_)
fold_cols = [c for c in res.columns
             if c.startswith("split") and c.endswith("test_f1_macro")]

table = res[[
    "param_knn__n_neighbors", "param_knn__weights", "param_knn__p",
    "mean_test_f1_macro", "std_test_f1_macro",
    "mean_test_balanced_accuracy", "mean_test_accuracy",
    "mean_test_f1_weighted", "mean_train_f1_macro", "mean_fit_time",
] + fold_cols].copy()
table = table.sort_values("mean_test_f1_macro", ascending=False).reset_index(drop=True)
table.columns = ["k", "weights", "p", "CV_macroF1", "CV_macroF1_std",
                 "CV_balAcc", "CV_acc", "CV_weightedF1", "Train_macroF1",
                 "fit_time_s"] + [f"fold{i+1}_macroF1" for i in range(len(fold_cols))]

print("\n【全部 24 组参数，按 CV Macro-F1 降序】")
print(table.round(4).to_string(index=False))

pivot = table.pivot_table(index="k", columns=["weights", "p"], values="CV_macroF1")
print("\n【透视表：不同 k x (weights, p) 的 CV Macro-F1】")
print(pivot.round(4).to_string())

pivot_std = table.pivot_table(index="k", columns=["weights", "p"], values="CV_macroF1_std")
print("\n【透视表：对应的标准差】")
print(pivot_std.round(4).to_string())

out_csv = RES_DIR / "knn_grid_search.csv"
table.round(6).to_csv(out_csv, index=False, encoding="utf-8-sig")
print("\n已保存:", out_csv, "存在:", out_csv.exists(), "大小:", out_csv.stat().st_size, "字节")
