# The project in simple words

**Vaidh** is a helper for a lawyer. It runs on your own computer. It does five things.

| Task | What the lawyer gets | How it works | Code |
|---|---|---|---|
| 1. Read files | Scans become text; dates and amounts are clickable | copy PDF text, or OCR if missing/broken; patterns find details; a file fingerprint (SHA-256) spots duplicates | `vaidh/ingest.py` |
| 2. Search law | Useful paragraphs and a short answer with sources | BM25 matches words, MiniLM matches meaning, Hybrid merges both; a graph follows "judgment → section → Act" links | `search.py`, `answer.py`, `graph.py` |
| 3. Better ranking | Useful paragraphs move up | a small model learns from 90 labelled question–paragraph pairs | `rerank.py`, `scripts/train_reranker.py` |
| 4. Evidence and meetings | Two payment stories side by side; claim checks; minutes | rules for payments and claims; a fine-tuned model gives each sentence one of 12 roles | `compare.py`, `meetings.py` |
| 5. Dependable | Clients never see each other's files; errors are explained | owner checks, old versions kept, failure logs, speed test | `matters.py`, `config.py` |

## The running example
Client A's petition says only INR 80,000 was received. The reply says INR 480,000 was paid on 28 March; the corrected
reply says 30 March. The app shows both accounts, marks the petition's date **missing**, and keeps the old link working.
It never says which side is right.

## Words you should know for the interview
* **BM25**: scores a paragraph by the question words in it; rare words count more.
* **Embedding**: a list of 384 numbers for a text; similar meaning gives similar numbers.
* **Hybrid / RRF**: each list gives a paragraph 1/(60+rank); add them and sort.
* **Reranker**: a second model that re-orders the top 20.
* **Recall@5**: share of expected paragraphs found in the top 5. **MRR@5**: 1 / position of the first correct one.
* **Macro-F1**: average F1 over the 12 roles, each counted equally.
* **CER**: wrong characters divided by total characters.

## Honest weak points (say these if asked)
* Re-ranking barely changed scores; both configurations tied on validation.
* The graph helped document rank on Q01 but hurt paragraph rank.
* Claim checking scores 9/9 on the given cases but only 2/6 exact decisions on new wording.
* The 90 labels were made by an AI assistant. **Read `training/relevance_pairs.jsonl` and correct any you disagree with,
  then rerun `train_reranker.py` and `evaluate.py`.**

# What you still have to do yourself (deadline 25 Dec 2026, 11:00 AM IST)
1. Run the app on your laptop from the README.
2. Check the labels, then change `checked_by` in `training/pair_specs.py` / `scripts/make_pairs.py` to say what you checked.
3. Record the 3–4 minute video (outline below).
4. Write the ten answers by hand (pointers below), scan to one PDF.
5. Upload code ZIP, video and PDF; test the links in a private window; submit the form.

## Video outline
* 0:00 Documents tab: Hindi page switched to OCR; click an amount; show the source.
* 0:45 Search tab: petition question, tick Graph evidence and reranker, open an answer source.
* 1:45 Compare tab: v1, then v2; run the nine cases.
* 2:30 Meetings tab: minutes, unassigned action, proposal not turned into a task.
* 3:00 Switch to Client B; Results tab: simulate a failure; say one unfinished thing.

## Where to find the evidence for the 10 handwritten answers
| # | Look at |
|---|---|
| 1 | Documents tab, Hindi page 2; `corruption()` and `extract_page()` in `ingest.py` |
| 2 | `import_file()` (hash comparison); `open_citation()` in `matters.py`; `tests/test_scenarios.py` |
| 3 | `results/search_eval.json` (pick a query such as Q01); `artifacts/coverage.json` |
| 4 | `results/graph_eval.json` → `detail` and `averages`; `graph.py` |
| 5 | a row with label 0 in `training/relevance_pairs.jsonl` (row = line number); `eligible_documents()` in `leakage.py` |
| 6 | `results/rerank_eval.json`; `results/reranker_training.json` |
| 7 | `results/claims_eval.json` C03 and C04; `payment_fields()` returns `None` for the missing date |
| 8 | `results/meeting_results.json`, `meeting_predictions.json`; `build_minutes()` |
| 9 | `results/comparison.json`; Client B invoice (INR 160,000, 7 April 2026); `visible_documents()`, `get_version()` |
| 10 | `results/benchmark.json`; `sparse_scores()` and `sparse_scores_python()` |
