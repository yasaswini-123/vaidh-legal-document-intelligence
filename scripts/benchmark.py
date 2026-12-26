"""Task 5: one change to the slowest part of Sparse search. Same ten requests, same full corpus, separate processes."""
import sys, json, time, resource, subprocess, platform, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.config import DATA, RESULTS, read_jsonl, write_json

REPEATS = 3

def child(mode):
    from vaidh.search import Index, filters_of
    from vaidh.metrics import references, recall_mrr
    ix, R = Index(), references()
    Q = read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")
    if mode == "before":
        ix.sparse_scores = ix.sparse_scores_python
    ix.sparse_scores("warm up")                      # one-time preparation is timed separately below
    times, tops, rec, mrr = [], [], [], []
    for rep in range(REPEATS):
        for q in Q:
            t = time.perf_counter(); res = ix.search(q["question"], "sparse", 5, **filters_of(q)); times.append((time.perf_counter() - t) * 1000)
            if rep == 0:
                out = [ix.result(i, s) for i, s in res]; r, m = recall_mrr(out, R[q["query_id"]])
                tops.append([x["passage_id"] for x in out]); rec.append(r); mrr.append(m)
    times.sort()
    print(json.dumps({"mean_ms": sum(times) / len(times), "median_ms": times[len(times) // 2],
                      "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "recall@5": sum(rec) / len(rec), "mrr@5": sum(mrr) / len(mrr), "tops": tops}))

if len(sys.argv) > 1:
    child(sys.argv[1])
else:
    out = {m: json.loads(subprocess.check_output([sys.executable, __file__, m]).decode().strip().splitlines()[-1]) for m in ("before", "after")}
    same = out["before"]["tops"] == out["after"]["tops"]
    rows = [{"version": {"before": "before: Python loop over passage dictionaries", "after": "after: precomputed sparse matrix"}[m],
             **{k: round(v, 3) for k, v in out[m].items() if k != "tops"}} for m in out]
    note = (f"Sparse (BM25) search, 10 public questions x {REPEATS} repeats, no result cache, {os.cpu_count()} CPU cores, "
            f"{platform.machine()}. Identical top-5 lists: {same}. Peak RSS is the whole Python process.")
    write_json(RESULTS / "benchmark.json", {"rows": rows, "note": note, "identical_top5": same})
    print(rows, note)
