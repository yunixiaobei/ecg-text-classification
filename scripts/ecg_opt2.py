# -*- coding: utf-8 -*-
"""补充实验：逐类分类报告 + 降维/特征选择优化（严格只用训练集做选择）"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'dataset'
RES = ROOT / 'results'

tr = pd.read_csv(DATA / 'ECG5000_TRAIN.txt', sep=r'\s+', header=None)
te = pd.read_csv(DATA / 'ECG5000_TEST.txt', sep=r'\s+', header=None)
ytr = tr.iloc[:, 0].astype(int).values
Xtr = tr.iloc[:, 1:].astype(float).values
yte = te.iloc[:, 0].astype(int).values
Xte = te.iloc[:, 1:].astype(float).values

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------- 1. KNN 基线逐类分类报告（复现表中 0.5736，确认口径一致）----------
base = Pipeline([('scaler', StandardScaler()),
                 ('clf', KNeighborsClassifier(n_neighbors=5))])
base.fit(Xtr, ytr)
yp = base.predict(Xte)
m = f1_score(yte, yp, average='macro')
print('KNN 基线 测试集 Macro-F1 = %.4f  (报告中为 0.5736)' % m)
rep = classification_report(yte, yp, labels=[1, 2, 3, 4, 5], zero_division=0, digits=4)
print(rep)
rows = []
for lab in [1, 2, 3, 4, 5]:
    mask = yte == lab
    tp = ((yp == lab) & mask).sum()
    prec = tp / max((yp == lab).sum(), 1)
    rec = tp / max(mask.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    rows.append({'主体模型': 'KNN（k=5, uniform）', '类别': lab,
                 'precision': round(prec, 4), 'recall': round(rec, 4),
                 'f1': round(f1, 4), 'support': int(mask.sum())})
pd.DataFrame(rows).to_csv(RES / 'ecg_knn_baseline_per_class.csv',
                          index=False, encoding='utf-8-sig')

# ---------- 2. 降维 / 特征选择（只做 5 折交叉验证，不碰测试集）----------
print()
print('%-28s %8s %8s' % ('配置', 'CV_MacroF1', 'std'))
print('-' * 48)
scores = {}


def run(name, pipe):
    r = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring='f1_macro', n_jobs=1)
    scores[name] = r
    print('%-28s %8.4f %8.4f' % (name, r.mean(), r.std()))


run('baseline KNN(5)', base)
for n in [5, 10, 15, 20, 30, 50]:
    run('PCA %d 维' % n,
        Pipeline([('s', StandardScaler()), ('p', PCA(n_components=n, random_state=42)),
                  ('k', KNeighborsClassifier(n_neighbors=5))]))
for k in [10, 20, 40, 60, 80, 100]:
    run('SelectKBest %d 维' % k,
        Pipeline([('s', StandardScaler()), ('f', SelectKBest(f_classif, k=k)),
                  ('k', KNeighborsClassifier(n_neighbors=5))]))

rows2 = [{'配置': k, 'CV_MacroF1': round(v.mean(), 4), 'std': round(v.std(), 4)}
         for k, v in scores.items()]
pd.DataFrame(rows2).to_csv(RES / 'ecg_opt2_cv.csv', index=False, encoding='utf-8-sig')

best_name = max(scores, key=lambda k: scores[k].mean())
print()
print('CV 最优配置:', best_name, round(scores[best_name].mean(), 4),
      '| 基线', round(scores['baseline KNN(5)'].mean(), 4),
      '| 提升', round(scores[best_name].mean() - scores['baseline KNN(5)'].mean(), 4))
