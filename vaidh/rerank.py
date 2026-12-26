"""Task 3: lightweight learned passage scorer over fixed pretrained embeddings and word-match features."""
import functools, json, re
import numpy as np, torch
from .config import MODELS, StepError
from .encoder import embed
from .search import tokenize

CUE_HOLD = re.compile(r"\b(we hold|we are of|held that|it is (clear|well)|therefore|court observed|this court)\b", re.I)
CUE_SUBMIT = re.compile(r"\b(learned (senior )?counsel|contend|submitt|argued|urged)", re.I)
CUE_FACT = re.compile(r"\b(filed|dated|trial court|appellant was|petition was|FIR)\b", re.I)
NAMES = ["dense_cosine", "best_sentence_cosine", "bm25", "idf_coverage", "bigram_overlap", "holding_cue", "submission_cue",
         "facts_cue", "log_length"]

def features(ix, question, passage_ids):
    """One row per passage index; also works for any passage in the loaded index."""
    q_words = tokenize(question)
    idf = {}
    for w in set(q_words):
        col = ix.vocab.get(w)
        df = 0 if col is None else ix.weights.indptr[col + 1] - ix.weights.indptr[col]
        idf[w] = np.log(1 + (len(ix.passages) - df + 0.5) / (df + 0.5))
    bm = ix.sparse_scores(question); qv = embed([question])[0]
    bigrams = set(zip(q_words, q_words[1:]))
    rows = []
    sents = [[s for s in re.split(r"(?<=[.?!])\s+", ix.text(i)) if len(s) > 30] or [ix.text(i)] for i in passage_ids]
    flat = embed([s for group in sents for s in group]); pos = 0
    for i, group in zip(passage_ids, sents):
        t = ix.text(i); words = tokenize(t); ws = set(words)
        best = float((flat[pos:pos + len(group)] @ qv).max()); pos += len(group)
        rows.append([float(ix.vectors[i] @ qv), best, bm[i] / (10 * max(1, len(set(q_words)))) * 3,
                     sum(v for w, v in idf.items() if w in ws) / max(1e-9, sum(idf.values())),
                     len(bigrams & set(zip(words, words[1:]))) / max(1, len(bigrams)),
                     float(bool(CUE_HOLD.search(t))), float(bool(CUE_SUBMIT.search(t))), float(bool(CUE_FACT.search(t))),
                     np.log1p(len(words)) / 6])
    return np.array(rows, dtype=np.float32)

@functools.lru_cache(maxsize=4)
def load_model(name="preferred"):
    try:
        if name == "preferred":
            name = json.loads((MODELS / "reranker" / "selection.json").read_text(encoding="utf-8"))["preferred"]
        m = torch.load(MODELS / "reranker" / f"{name}.pt", weights_only=True)
    except FileNotFoundError:
        raise StepError("load_reranker", "Reranker checkpoint missing. Run: python scripts/train_reranker.py")
    return m

def score(model, X):
    x = (X - model["mean"].numpy()) / model["std"].numpy()
    return x @ model["weights"].numpy() + float(model["bias"])

def rerank(ix, question, candidates, name="preferred"):
    """candidates: [(passage_index, hybrid_score)] -> the same pool sorted by the learned score."""
    ids = [i for i, _ in candidates]
    if not ids:
        return []
    s = score(load_model(name), features(ix, question, ids))
    return [(ids[j], float(s[j])) for j in np.argsort(-s, kind="stable")]

def rerank_or_fallback(ix, question, candidates, name="preferred"):
    """If the model cannot load, keep Hybrid order and say so instead of inventing scores."""
    try:
        return rerank(ix, question, candidates, name), None
    except (StepError, OSError, RuntimeError) as e:
        return candidates, f"Limited result: reranker step failed ({e}). Showing Hybrid order."
