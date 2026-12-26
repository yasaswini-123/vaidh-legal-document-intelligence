"""Task 2: Sparse (BM25), Dense (MiniLM) and Hybrid (reciprocal rank fusion) search over all 244 records."""
import json, math, re, functools
from collections import Counter
import numpy as np
from scipy import sparse
from .config import ART, StepError, write_json
from .corpus import documents, build_passages
from .encoder import embed

K1, B, RRF_K, DEPTH = 1.4, 0.75, 60, 100
STOP = set("a an and are as at be been but by can could did do does for from had has have how if in into is it its "
           "may might must no nor not of on or shall should so such than that the their them then there these they "
           "this those to was were what when where which who will with would".split())

def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP or w == "not"]

def embed_text(doc, p):
    return f'{doc["title"][:80]}. {doc["text"][p["offset_start"]:p["offset_end"]]}'

def build_index():
    passages = build_passages(); docs = documents()
    vocab, rows, cols, vals, lengths = {}, [], [], [], []
    for i, p in enumerate(passages):
        d = docs[p["document_id"]]
        c = Counter(tokenize(d["title"] + " " + d["text"][p["offset_start"]:p["offset_end"]]))
        lengths.append(sum(c.values()))
        for w, f in c.items():
            rows.append(i); cols.append(vocab.setdefault(w, len(vocab))); vals.append(f)
    n = len(passages); tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
    lengths = np.array(lengths, dtype=np.float32)
    df = np.diff(tf.tocsc().indptr)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    w = tf.tocoo()
    w.data = idf[w.col] * w.data * (K1 + 1) / (w.data + K1 * (1 - B + B * lengths[w.row] / lengths.mean()))
    ART.mkdir(exist_ok=True)
    sparse.save_npz(ART / "bm25.npz", w.tocsc())
    np.save(ART / "dense.npy", embed([embed_text(docs[p["document_id"]], p) for p in passages]).astype(np.float16))
    write_json(ART / "passages.json", passages)
    write_json(ART / "vocab.json", vocab)
    cov = {"records": len({p["document_id"] for p in passages}), "words": sum(d["word_count"] for d in docs.values()),
           "passages": n, "sparse_indexed": n, "dense_indexed": n, "vocabulary": len(vocab)}
    write_json(ART / "coverage.json", cov)
    return cov

class Index:
    def __init__(self):
        try:
            self.passages = json.loads((ART / "passages.json").read_text(encoding="utf-8"))
            self.vocab = json.loads((ART / "vocab.json").read_text(encoding="utf-8"))
            self.weights = sparse.load_npz(ART / "bm25.npz")
            self.vectors = np.load(ART / "dense.npy").astype(np.float32)
            self.coverage = json.loads((ART / "coverage.json").read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise StepError("load_index", f"Index missing ({e.filename}). Run: python scripts/build_index.py")
        self.docs = documents()
        self.by_id = {p["passage_id"]: i for i, p in enumerate(self.passages)}

    def text(self, i):
        p = self.passages[i]
        return self.docs[p["document_id"]]["text"][p["offset_start"]:p["offset_end"]]

    def allowed(self, court=None, decision_date_to=None, document_type=None, doc_ids=None):
        """Filter BEFORE ranking. A record with unknown metadata is excluded only when that filter is set."""
        ok = {}
        for did, d in self.docs.items():
            ok[did] = not ((court and d["court"] != court)
                           or (decision_date_to and not (d["decision_date"] and d["decision_date"] <= decision_date_to))
                           or (document_type and d["document_type"] != document_type)
                           or (doc_ids is not None and did not in doc_ids))
        return np.array([ok[p["document_id"]] for p in self.passages])

    def sparse_scores(self, q):
        cols = [self.vocab[w] for w in tokenize(q) if w in self.vocab]
        return np.asarray(self.weights[:, cols].sum(axis=1)).ravel() if cols else np.zeros(len(self.passages))

    def sparse_scores_python(self, q):
        """Slow unoptimised BM25 loop kept only as the 'before' measurement for Task 5."""
        if not hasattr(self, "_rows"):
            m = self.weights.tocsr()
            self._rows = [dict(zip(m.indices[m.indptr[i]:m.indptr[i+1]].tolist(), m.data[m.indptr[i]:m.indptr[i+1]].tolist()))
                          for i in range(m.shape[0])]
        cols = [self.vocab[w] for w in tokenize(q) if w in self.vocab]
        return np.array([sum(r.get(c, 0.0) for c in cols) for r in self._rows])

    def dense_scores(self, q):
        return self.vectors @ embed([q])[0]

    @staticmethod
    def _top(scores, mask, k, positive=False):
        s = np.where(mask, scores, -np.inf)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > -np.inf and (not positive or s[i] > 0)]

    def search(self, q, method="hybrid", k=20, **filters):
        mask = self.allowed(**filters)
        if method == "sparse":
            return self._top(self.sparse_scores(q), mask, k, positive=True)
        if method == "dense":
            return self._top(self.dense_scores(q), mask, k)
        fused = Counter()
        for m in ("sparse", "dense"):
            for rank, (i, _) in enumerate(self.search(q, m, DEPTH, **filters), 1):
                fused[i] += 1 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]

    def result(self, i, score):
        p = self.passages[i]; d = self.docs[p["document_id"]]
        return {**p, "score": round(score, 5), "title": d["title"], "court": d["court"], "date": d["decision_date"],
                "type": d["document_type"], "text": self.text(i)}

FILTER_KEYS = ("court", "decision_date_to", "document_type")

def filters_of(q):
    return {k: q.get(k) for k in FILTER_KEYS}
