"""Build training/relevance_pairs.jsonl and check the rules in the assignment."""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vaidh.search import Index
from vaidh.leakage import eligible_documents
from vaidh.config import TRAINING
from training.pair_specs import SPECS

ix, el = Index(), eligible_documents()
rows = []
for qid, (q, items) in SPECS.items():
    for i, label, reason in items:
        p = ix.passages[i]; did = p["document_id"]
        assert did in el, f"{qid} {i}: not an eligible train record"
        rows.append({"question_id": qid, "split": "validation" if qid[0] == "V" else "train", "question": q,
                     "passage_id": p["passage_id"], "document_id": did, "case_family_id": el[did],
                     "offset_start": p["offset_start"], "offset_end": p["offset_end"], "passage": ix.text(i),
                     "label": label, "reason": reason,
                     "checked_by": "AI-assisted labelling (Claude) from the passage text; student review pending"})
fam = {s: {r["case_family_id"] for r in rows if r["split"] == s} for s in ("train", "validation")}
assert not fam["train"] & fam["validation"], f"family overlap {fam['train'] & fam['validation']}"
assert len({(r["question_id"], r["passage_id"]) for r in rows}) == len(rows), "duplicate rows"
for q in SPECS:
    assert {r["label"] for r in rows if r["question_id"] == q} == {0, 1}, q
with open(TRAINING / "relevance_pairs.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(len(rows), "rows,", len(SPECS), "questions,", {k: len(v) for k, v in fam.items()}, "families")
