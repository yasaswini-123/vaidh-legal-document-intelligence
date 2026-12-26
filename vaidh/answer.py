"""Extractive answer: every sentence is copied from a retrieved passage and linked to it."""
import re
import numpy as np
from .encoder import embed
from .search import tokenize

LIMITING = re.compile(r"\b(however|but|not|cannot|no longer|unless|barred|except|reject|dismiss|estopped|discharge)", re.I)
SENT = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"'(])")
MIN_SIM, MIN_COVER = 0.55, 0.45   # set by hand on a few in/out-of-scope questions
INSUFFICIENT = "The supplied sources are not sufficient to answer this question."

def sentences(text):
    pos = 0
    for part in SENT.split(text):
        s = text.find(part, pos); pos = s + len(part)
        if 60 <= len(part) <= 500 and len(part.split()) >= 10 and not part.rstrip().endswith("?"):
            yield s, part

def answer(question, results, n=4):
    """results: ranked passage dicts. Returns sentences with offsets, or says the sources are insufficient."""
    cands = []
    for rank, r in enumerate(results[:6], 1):
        for s, t in sentences(r["text"]):
            cands.append({"rank": rank, "passage_id": r["passage_id"], "document_id": r["document_id"], "title": r["title"],
                          "offset_start": r["offset_start"] + s, "offset_end": r["offset_start"] + s + len(t), "text": " ".join(t.split())})
    q_words = set(tokenize(question))
    seen_words = set(tokenize(" ".join(r["text"] for r in results[:6])))
    cover = len(q_words & seen_words) / max(1, len(q_words))
    if not cands:
        return {"sufficient": False, "message": INSUFFICIENT, "sentences": [], "coverage": cover, "best_similarity": 0}
    vecs = embed([question] + [c["text"] for c in cands]); sims = vecs[1:] @ vecs[0]
    for c, v, s in zip(cands, vecs[1:], sims):
        c["vec"], c["sim"] = v, float(s)
        c["score"] = float(s) + 0.15 * len(q_words & set(tokenize(c["text"]))) / max(1, len(q_words)) - 0.01 * c["rank"]
    best = float(sims.max())
    if best < MIN_SIM or cover < MIN_COVER:
        return {"sufficient": False, "message": INSUFFICIENT, "sentences": [], "coverage": round(cover, 2), "best_similarity": round(best, 2)}
    picked = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if c["sim"] >= MIN_SIM - 0.1 and all(float(c["vec"] @ p["vec"]) < 0.85 for p in picked):
            picked.append(c)
        if len(picked) == n:
            break
    if not any(LIMITING.search(p["text"]) for p in picked):      # show evidence that may limit the claim
        for c in sorted(cands, key=lambda c: -c["score"]):
            if LIMITING.search(c["text"]) and c["sim"] >= MIN_SIM - 0.1 and c not in picked:
                picked.append(c); break
    for p in picked:
        p["may_limit"] = bool(LIMITING.search(p["text"]))
        del p["vec"]
    return {"sufficient": True, "sentences": picked, "coverage": round(cover, 2), "best_similarity": round(best, 2),
            "message": "Sentences are quoted from the sources. 'May limit' is a keyword flag: read the passage to confirm."}
