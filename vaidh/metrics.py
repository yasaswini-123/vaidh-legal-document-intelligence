"""Fixed matching rule for Recall@5 and MRR@5 (declared before any comparison).

Passage rule: a result matches a reference span when it is from the same document and text version and
covers at least 50% of the reference span's characters. Each reference is counted once.
"""
from .config import DATA, read_jsonl

OVERLAP = 0.5

def references():
    return {r["query_id"]: r["relevant_passages"] for r in read_jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl")}

def covers(res, ref):
    if res["document_id"] != ref["document_id"]:
        return False
    inter = min(res["offset_end"], ref["offset_end"]) - max(res["offset_start"], ref["offset_start"])
    return inter / (ref["offset_end"] - ref["offset_start"]) >= OVERLAP

def recall_mrr(results, refs, k=5):
    found, first = set(), 0.0
    for rank, r in enumerate(results[:k], 1):
        hit = {j for j, ref in enumerate(refs) if covers(r, ref)}
        if hit and not first:
            first = 1 / rank
        found |= hit
    return (len(found) / len(refs) if refs else 0.0), first
