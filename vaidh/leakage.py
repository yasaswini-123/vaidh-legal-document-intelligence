"""Keep public questions' evidence out of training: only train-split records that do not quote a reference passage."""
import re
from .config import DATA, read_jsonl
from .corpus import documents
from .metrics import references

def shingles(t, n=10):
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

def eligible_documents():
    splits = read_jsonl(DATA / "clean_corpus" / "splits.jsonl")
    held_families = {s["case_family_id"] for s in splits if s["split"] != "train"}
    ref = set()
    for passages in references().values():
        for p in passages:
            ref |= shingles(p["exact_text"])
    ref_docs = {p["document_id"] for ps in references().values() for p in ps}
    return {s["document_id"]: s["case_family_id"] for s in splits
            if s["split"] == "train" and s["case_family_id"] not in held_families and s["document_id"] not in ref_docs
            and not (shingles(documents()[s["document_id"]]["text"]) & ref)}
