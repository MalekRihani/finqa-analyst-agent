"""Figure + error analysis for the retrieval tool (test set)."""
import sys, json
sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report import load
from retriever import Retriever

res = json.load(open("results/retrieval.json"))
ks = [1, 3, 5, 10]
fig, ax = plt.subplots(figsize=(6.4, 4))
style = {"BM25": ("#9aa5b1", "o"), "TF-IDF": ("#5b8def", "s"), "Hybrid (ours)": ("#e4572e", "D")}
for name, rec in res["full_recall"].items():
    c, m = style[name]
    ax.plot(ks, [100 * rec[str(k)] for k in ks], marker=m, color=c, lw=2, label=name)
ax.set_xticks(ks); ax.set_xlabel("evidence units returned by search (k)")
ax.set_ylabel("% questions with ALL gold evidence found")
ax.set_title("FinQA test (1,147 questions): can the agent find what it needs?")
ax.grid(alpha=.3); ax.legend(frameon=False); ax.set_ylim(25, 95)
fig.tight_layout(); fig.savefig("figures/retrieval_recall.png", dpi=150)

# where does hybrid@5 fail?
test, retr = load("test"), Retriever()
groups = {}
for r in test:
    top = {u for u, _, _ in retr.search(r.question, r.units, k=5)}
    kind = ("table only" if all(g.startswith("table") for g in r.gold_ids) else
            "text only" if all(g.startswith("text") for g in r.gold_ids) else "table + text")
    n = "1 fact" if len(r.gold_ids) == 1 else "2+ facts"
    for key in (kind, n):
        a = groups.setdefault(key, [0, 0]); a[0] += set(r.gold_ids) <= top; a[1] += 1
out = {k: {"n": v[1], "recall@5": round(v[0] / v[1], 3)} for k, v in groups.items()}
json.dump(out, open("results/retrieval_breakdown.json", "w"), indent=2)
print(json.dumps(out, indent=1))
