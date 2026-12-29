# -*- coding: utf-8 -*-
"""种子重复实验：验证 emb_200 相对 baseline 的提升是否稳定"""
import re
import time
from collections import Counter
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


sp = pd.read_csv(RES / "bbc_split_index.csv", encoding="utf-8-sig")
tok = {f: tokenize((DATA / f).read_text(encoding="utf-8")) for f in sp["file"]}
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
label2id = {c: i for i, c in enumerate(CLASSES)}
wc = Counter(t for f in sp.loc[sp["split"] == "train", "file"] for t in tok[f])
itos = ["<pad>", "<unk>"] + sorted([w for w, c in wc.items() if c >= 2],
                                   key=lambda w: (-wc[w], w))
stoi = {w: i for i, w in enumerate(itos)}
VOCAB = len(itos)
MAX_LEN = 500


def encode(tokens):
    ids = [stoi.get(t, 1) for t in tokens[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))


arrays = {}
for s in ["train", "val"]:
    sub = sp[sp["split"] == s]
    arrays[s] = (np.array([encode(tok[f]) for f in sub["file"]], dtype=np.int64),
                 np.array([label2id[c] for c in sub["category"]], dtype=np.int64))


class TextCNN(nn.Module):
    def __init__(self, vocab, embed_dim=100, nf=100, ks=(2, 3, 4), drop=0.5, nc=5):
        super().__init__()
        self.embedding = nn.Embedding(vocab, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, nf, k) for k in ks])
        self.dropout = nn.Dropout(drop)
        self.fc = nn.Linear(nf * len(ks), nc)

    def forward(self, x):
        e = self.embedding(x).transpose(1, 2)
        return self.fc(self.dropout(torch.cat(
            [torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)))


def run_epoch(model, loader, crit, opt=None):
    model.train() if opt else model.eval()
    tot, P, T = 0.0, [], []
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in loader:
            lo = model(xb)
            l = crit(lo, yb)
            if opt:
                opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * xb.size(0)
            P.append(lo.argmax(1).numpy()); T.append(yb.numpy())
    yt, yp = np.concatenate(T), np.concatenate(P)
    return tot / len(loader.dataset), accuracy_score(yt, yp), f1_score(yt, yp, average="macro")


def train(embed_dim, seed, EPOCHS=25, PATIENCE=5):
    torch.manual_seed(seed); np.random.seed(seed)
    (Xtr, ytr), (Xva, yva) = arrays["train"], arrays["val"]
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=32, shuffle=True, generator=g)
    vl = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)), batch_size=128)
    m = TextCNN(VOCAB, embed_dim=embed_dim)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best, ep_best, wait = -1, 0, 0
    for ep in range(1, EPOCHS + 1):
        run_epoch(m, tl, crit, opt)
        _, va_acc, va_f1 = run_epoch(m, vl, crit)
        if va_f1 > best:
            best, ep_best, wait = va_f1, ep, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return best, va_acc, ep_best


rows = []
t0 = time.time()
for emb in [100, 200, 300]:
    for seed in [42, 7, 2024]:
        f1, acc, ep = train(emb, seed)
        rows.append({"embed_dim": emb, "seed": seed, "val_macro_f1": f1,
                     "val_acc": acc, "best_epoch": ep})
        print(f"emb={emb} seed={seed} val_F1={f1:.4f} acc={acc:.4f} ep={ep}", flush=True)
        pd.DataFrame(rows).to_csv(RES / "bbc_seed_repeat.csv", index=False, encoding="utf-8-sig")

df = pd.DataFrame(rows)
print("\n--- 汇总 ---")
print(df.groupby("embed_dim")["val_macro_f1"].agg(["mean", "std", "min", "max"]).round(4).to_string())
print("\n总耗时 %.0fs" % (time.time() - t0))
print("DONE")
