"""Paired bootstrap: is Hybrid better than TF-IDF (the stronger baseline) at k=5 on test?"""
import sys, json
import numpy as np
sys.path.insert(0, "src")
from report import load
from retriever import Retriever

test = load("test")
def hits(retr, k=5):
    return np.array([set(r.gold_ids) <= {u for u, _, _ in retr.search(r.question, r.units, k=k)} for r in test], float)
h, t = hits(Retriever("hybrid")), hits(Retriever("tfidf"))
d = h - t
rng = np.random.default_rng(0)
boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
out = {"recall@5_hybrid": h.mean(), "recall@5_tfidf": t.mean(), "gain_points": 100 * d.mean(),
       "ci95_points": [100 * lo, 100 * hi], "questions_won": int((d > 0).sum()), "questions_lost": int((d < 0).sum())}
json.dump(out, open("results/significance.json", "w"), indent=2)
print(out)
