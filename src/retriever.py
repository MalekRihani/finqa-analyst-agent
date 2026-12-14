"""Find the evidence (sentences / table rows) needed to answer a question about one report."""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

TB, YB = 0.4, 0.25  # tuned on the FinQA dev set (see evaluate_retrieval.py)
TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
YEAR = re.compile(r"\b(19|20)\d{2}\b")


def tokenize(s):
    return TOKEN.findall(s.lower())


class Retriever:
    """Ranks the evidence units of a single report for a question.

    method = "bm25" | "tfidf" | "hybrid" (BM25 + TF-IDF + a boost for table rows that mention
    the years or numbers asked about, since most FinQA answers come from tables).
    """

    def __init__(self, method="hybrid", table_boost=TB, year_boost=YB):
        self.method, self.table_boost, self.year_boost = method, table_boost, year_boost

    @staticmethod
    def _norm(x):
        x = np.asarray(x, dtype=float)
        rng = x.max() - x.min()
        return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)

    def scores(self, question, units):
        ids, texts = list(units.keys()), list(units.values())
        q = tokenize(question)
        bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts]).get_scores(q)
        if self.method == "bm25":
            return ids, np.asarray(bm25)
        tf = TfidfVectorizer(token_pattern=r"[a-z]+|\d+(?:\.\d+)?", sublinear_tf=True)
        m = tf.fit_transform(texts + [question])
        cos = (m[:-1] @ m[-1].T).toarray().ravel()
        if self.method == "tfidf":
            return ids, cos
        s = 0.5 * self._norm(bm25) + 0.5 * self._norm(cos)
        years = set(m.group(0) for m in YEAR.finditer(question))
        for i, (uid, t) in enumerate(zip(ids, texts)):
            if uid.startswith("table_"):
                s[i] += self.table_boost
            if years and any(y in t for y in years):
                s[i] += self.year_boost * len([y for y in years if y in t]) / len(years)
        return ids, s

    def search(self, question, units, k=5):
        ids, s = self.scores(question, units)
        order = np.argsort(-s, kind="stable")[:k]
        return [(ids[i], units[ids[i]], float(s[i])) for i in order]
