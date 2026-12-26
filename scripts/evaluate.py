"""Repeat every measured check except meeting training. Writes results/*.json."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from vaidh.config import ROOT, DATA, RESULTS, read_jsonl, write_json
from vaidh.search import Index, filters_of
from vaidh.graph import graph_search
from vaidh.rerank import rerank
from vaidh.metrics import references, recall_mrr
from vaidh.answer import answer
from vaidh.compare import payment_fields, check_claim, petition_question
from vaidh.ingest import load_registry, entities, reset_demo
from vaidh.matters import get_version

reset_demo()
ix, R = Index(), references()
Q = read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")
petition_text = get_version("matter-a", "matter-a-petition", "v1")["pages"]["1"]["text"]
derived = petition_question(petition_text)

def question_of(q):
    return derived if q["input_type"] == "petition" else q["question"]     # same question for every method

def scored(cands, refs):
    res = [ix.result(i, s) for i, s in cands]
    r, m = recall_mrr(res, refs)
    docs = list(dict.fromkeys(x["document_id"] for x in res))[:5]
    want = {x["document_id"] for x in refs}
    return {"recall@5": r, "mrr@5": m, "doc_recall@5": len(want & set(docs)) / len(want),
            "doc_mrr@5": next((1 / (k + 1) for k, d in enumerate(docs) if d in want), 0.0),
            "top5": [x["passage_id"] for x in res[:5]], "scores": [round(float(s), 4) for _, s in cands[:5]]}

def table(per):
    methods = next(iter(per.values())).keys()
    return {m: {k: round(float(np.mean([per[q][m][k] for q in per])), 4) for k in ("recall@5", "mrr@5", "doc_recall@5", "doc_mrr@5")} for m in methods}

search, ranked = {}, {}
for q in Q:
    qid, text, f = q["query_id"], question_of(q), filters_of(q)
    search[qid] = {m: scored(ix.search(text, m, 20, **f), R[qid]) for m in ("sparse", "dense", "hybrid")}
    pool = ix.search(text, "hybrid", 20, **f)
    ranked[qid] = {"hybrid": scored(pool, R[qid]), "A_pointwise": scored(rerank(ix, text, pool, "A_pointwise"), R[qid]),
                   "B_pairwise": scored(rerank(ix, text, pool, "B_pairwise"), R[qid]), "pool_size": {"n": len(pool)}}
    ranked[qid].pop("pool_size")
write_json(RESULTS / "search_eval.json", {"petition_question": derived, "coverage": ix.coverage, "averages": table(search), "per_question": search})
write_json(RESULTS / "rerank_eval.json", {"averages": table(ranked), "per_question": ranked})

graph, detail = {}, {}
for q in [x for x in Q if x["query_id"] in ("Q01", "Q04", "Q09")]:
    qid, f = q["query_id"], filters_of(q)
    off = ix.search(q["question"], "hybrid", 20, **f); on, paths = graph_search(ix, q["question"], 20, **f)
    graph[qid] = {"graph_off": scored(off, R[qid]), "graph_on": scored(on, R[qid])}
    ans = {k: answer(q["question"], [ix.result(i, s) for i, s in v[:6]]) for k, v in (("off", off), ("on", on))}
    detail[qid] = {"paths": [{"passage_id": ix.passages[i]["passage_id"], **p} for i, p in paths.items()],
                   "answer_off": ans["off"], "answer_on": ans["on"]}
write_json(RESULTS / "graph_eval.json", {"averages": table(graph), "per_question": graph, "detail": detail})

claims, rows = read_jsonl(DATA / "references" / "claim_checks.jsonl"), []
for c in claims:
    r = check_claim(c["matter_id"], c["claim"], c["cited_evidence"])          # reference_status is not passed in
    want = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
    rows.append({"claim_id": c["claim_id"], **r, "expected": want, "correct": r["decision"] == want})
write_json(RESULTS / "claims_eval.json", {"accuracy": round(sum(x["correct"] for x in rows) / len(rows), 4),
    "false_acceptance_rate": round(sum(x["decision"] == "supported" and x["expected"] == "unsupported" for x in rows) / sum(x["expected"] == "unsupported" for x in rows), 4),
    "counts": {d: sum(x["decision"] == d for x in rows) for d in ("supported", "unsupported", "needs review")}, "rows": rows})

comparison = {f"{d}@{v}": payment_fields("matter-a", d, v) for d, v in
              (("matter-a-petition", "v1"), ("matter-a-response", "v1"), ("matter-a-response", "v2"))}
write_json(RESULTS / "comparison.json", comparison)

def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

import unicodedata
norm = lambda t: " ".join(unicodedata.normalize("NFC", t).split())
reg, ocr = load_registry()["documents"], []
for ref in read_jsonl(DATA / "references" / "ocr_ground_truth.jsonl"):
    page = reg[(ref["path"].split("/")[-1])[:-4]]["versions"]["v1"]["pages"]["1"]
    a, b = norm(page["text"]), norm(ref["reference_text"])
    ocr.append({"document": ref["document_id"], "method": page["method"], "reference_chars": len(b),
                "errors": edit_distance(a, b), "cer": round(edit_distance(a, b) / len(b), 4), "extracted": page["text"]})
write_json(RESULTS / "ocr_eval.json", {"normalisation": "NFC, runs of whitespace collapsed to one space", "pages": ocr})

gold = read_jsonl(ROOT / "training" / "ner_expected.jsonl")
tp = fp = fn = 0; errors = []
for g in gold:
    text = reg[g["document_id"]]["versions"][g["version_id"]]["pages"][str(g["page"])]["text"]
    got = {(e["label"], " ".join(e["text"].split())) for e in entities(text)}
    want = {(l, t) for l, t in g["entities"]}
    tp += len(got & want); fp += len(got - want); fn += len(want - got)
    errors += [{"document": g["document_id"], "missed": sorted(want - got), "extra": sorted(got - want)}]
p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
write_json(RESULTS / "ner_eval.json", {"documents": len(gold), "expected": tp + fn, "precision": round(p, 4), "recall": round(r, 4),
    "f1": round(2 * p * r / max(1e-9, p + r), 4), "matching": "unique (label, text) per document", "errors": errors})

import json
for n in ("search_eval", "rerank_eval", "graph_eval"):
    print(n, json.dumps(json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))["averages"]))
for n in ("claims_eval", "ner_eval"):
    d = json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8")); d.pop("rows", None); print(n, d)
print([(o["document"], o["cer"]) for o in ocr]); print(derived)
print({k: {f: v[f]["value"] for f in ("status", "amount", "date")} for k, v in comparison.items()})
