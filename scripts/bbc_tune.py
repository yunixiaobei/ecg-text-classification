# -*- coding: utf-8 -*-
"""阶段5：TextCNN 对照实验（只看验证集，测试集不参与）"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "bbc"
RES = ROOT / "results"

QUOTE_MAP = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
             "\u2013": "-", "\u2014": "-", "\u00a0": " "}
URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+")
NUM_RE = re.compile(r"\d[\d,\.]*\d|\d")
TOKEN_RE = re.compile(r"[a-z]+|<num>")


def tokenize(raw):
    t = raw.strip()
    for k, v in QUOTE_MAP.items():
        t = t.replace(k, v)
    t = URL_RE.sub(" ", t).lower()
    t = NUM_RE.sub(" <num> ", t)
    t = t.replace("'", "")
    t = re.sub(r"[^a-z<>\s]", " ", t)
    return TOKEN_RE.findall(re.sub(r"\s+", " ", t).strip())


print("读取正文并分词 ...", flush=True)
sp = pd.read_csv(RES / "bbc_split_index.csv", encoding="utf-8-sig")
tok = {f: tokenize((DATA / f).read_text(encoding="utf-8")) for f in sp["file"]}
print("完成", len(tok), "篇", flush=True)

CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
label2id = {c: i for i, c in enumerate(CLASSES)}
tr_files = sp.loc[sp["split"] == "train", "file"].tolist()

from collections import Counter
wc = Counter(t for f in tr_files for t in tok[f])
itos = ["<pad>", "<unk>"] + sorted([w for w, c in wc.items() if c >= 2],
                                   key=lambda w: (-wc[w], w))
stoi = {w: i for i, w in enumerate(itos)}
VOCAB = len(itos)
print("词表", VOCAB, flush=True)


def encode(tokens, max_len):
    ids = [stoi.get(t, 1) for t in tokens[:max_len]]
    return ids + [0] * (max_len - len(ids))


def build_arrays(max_len):
    out = {}
    for s in ["train", "val"]:
        sub = sp[sp["split"] == s]
        X = np.array([encode(tok[f], max_len) for f in sub["file"]], dtype=np.int64)
        y = np.array([label2id[c] for c in sub["category"]], dtype=np.int64)
        out[s] = (X, y)
    return out


class TextCNN(nn.Module):
    def __init__(self, vocab, embed_dim=100, num_filters=100,
                 kernel_sizes=(2, 3, 4), dropout=0.5, num_classes=5):
        super().__init__()
        self.embedding = nn.Embedding(vocab, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        e = self.embedding(x).transpose(1, 2)
        feats = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.dropout(torch.cat(feats, dim=1)))


def run_epoch(model, loader, criterion, opt=None):
    model.train() if opt else model.eval()
    tot, P, T = 0.0, [], []
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * xb.size(0)
            P.append(logits.argmax(1).numpy()); T.append(yb.numpy())
    yt, yp = np.concatenate(T), np.concatenate(P)
    return tot / len(loader.dataset), accuracy_score(yt, yp), f1_score(yt, yp, average="macro")


def train_one(cfg, EPOCHS=25, PATIENCE=5, SEED=42):
    torch.manual_seed(SEED); np.random.seed(SEED)
    arrays = build_arrays(cfg["max_len"])
    (Xtr, ytr), (Xva, yva) = arrays["train"], arrays["val"]
    g = torch.Generator().manual_seed(SEED)
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=32, shuffle=True, generator=g)
    vl = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                    batch_size=128)
    model = TextCNN(VOCAB, embed_dim=cfg["embed_dim"], num_filters=100,
                    kernel_sizes=cfg["kernels"], dropout=cfg["dropout"])
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, best_ep, wait, hist = -1, 0, 0, []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        trl, tra, trf = run_epoch(model, tl, crit, opt)
        val_, vaa, vaf = run_epoch(model, vl, crit)
        hist.append(dict(epoch=ep, train_loss=trl, train_acc=tra,
                         val_loss=val_, val_acc=vaa, val_f1=vaf))
        if vaf > best:
            best, best_ep, wait = vaf, ep, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    h = pd.DataFrame(hist)
    best_row = h.loc[h["epoch"] == best_ep].iloc[0]
    return {"exp": cfg["name"], "kernels": str(cfg["kernels"]),
            "embed_dim": cfg["embed_dim"], "dropout": cfg["dropout"],
            "lr": cfg["lr"], "max_len": cfg["max_len"],
            "best_epoch": best_ep, "epochs_run": len(h),
            "val_macro_f1": best, "val_acc": best_row["val_acc"],
            "val_loss": best_row["val_loss"], "train_loss": best_row["train_loss"],
            "last_train_acc": h["train_acc"].iloc[-1],
            "gap_loss": best_row["val_loss"] - best_row["train_loss"],
            "seconds": round(time.time() - t0, 1)}, h


BASE = dict(kernels=(2, 3, 4), embed_dim=100, dropout=0.5, lr=1e-3, max_len=500)
configs = [
    dict(BASE, name="baseline"),
    dict(BASE, name="ker_345", kernels=(3, 4, 5)),
    dict(BASE, name="ker_2345", kernels=(2, 3, 4, 5)),
    dict(BASE, name="emb_50", embed_dim=50),
    dict(BASE, name="emb_200", embed_dim=200),
    dict(BASE, name="drop_03", dropout=0.3),
    dict(BASE, name="drop_07", dropout=0.7),
    dict(BASE, name="lr_5e4", lr=5e-4),
    dict(BASE, name="lr_2e3", lr=2e-3),
    dict(BASE, name="len_400", max_len=400),
    dict(BASE, name="len_600", max_len=600),
]

rows, all_hist = [], []
for i, cfg in enumerate(configs, 1):
    r, h = train_one(cfg)
    h = h.assign(exp=cfg["name"])
    rows.append(r); all_hist.append(h)
    print(f"[{i}/{len(configs)}] {cfg['name']:10s} val_F1={r['val_macro_f1']:.4f} "
          f"ep={r['best_epoch']:2d} {r['seconds']}s", flush=True)
    pd.DataFrame(rows).to_csv(RES / "bbc_tune_results.csv", index=False, encoding="utf-8-sig")

pd.concat(all_hist).to_csv(RES / "bbc_tune_histories.csv", index=False, encoding="utf-8-sig")
print("DONE")
print(pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
      .round(4).to_string(index=False))
