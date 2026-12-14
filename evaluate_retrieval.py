"""How often does the agent's search tool surface ALL the evidence a question needs?

FinQA marks the gold sentences / table rows for each question. A question is "answerable"
from the top-k results only if every gold unit is in them. Boosts are tuned on dev, reported on test.
"""
import sys, json, itertools
sys.path.insert(0, "src")
from report import load
from retriever import Retriever

KS = [1, 3, 5, 10]


def full_recall(data, retr, ks=KS):
    hits = {k: 0 for k in ks}
    for r in data:
        ranked = [uid for uid, _, _ in retr.search(r.question, r.units, k=max(ks))]
        for k in ks:
            hits[k] += set(r.gold_ids) <= set(ranked[:k])
    return {k: hits[k] / len(data) for k in ks}


if __name__ == "__main__":
    dev, test = load("dev"), load("test")
    # tune the hybrid boosts on dev only (objective: full recall@3)
    best = None
    for tb, yb in itertools.product([0, 0.1, 0.25, 0.4, 0.6], [0, 0.15, 0.25, 0.4]):
        r3 = full_recall(dev, Retriever("hybrid", tb, yb), ks=[3])[3]
        if best is None or r3 > best[0]:
            best = (r3, tb, yb)
    print(f"dev-tuned hybrid: table_boost={best[1]} year_boost={best[2]} (dev R@3={best[0]:.3f})")

    rows = {}
    avg_units = sum(len(r.units) for r in test) / len(test)
    for name, retr in [("BM25", Retriever("bm25")), ("TF-IDF", Retriever("tfidf")),
                       ("Hybrid (ours)", Retriever("hybrid", best[1], best[2]))]:
        rows[name] = full_recall(test, retr)
        print(name, {f"R@{k}": round(v, 3) for k, v in rows[name].items()})
    json.dump({"test_questions": len(test), "avg_units_per_report": avg_units,
               "hybrid_params": {"table_boost": best[1], "year_boost": best[2]}, "full_recall": rows},
              open("results/retrieval.json", "w"), indent=2)
    print(f"avg evidence units per report: {avg_units:.1f}")
