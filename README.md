# Vaidh: a local legal research assistant

Applied AI Developer assignment, Exploration Lab, IIT Kanpur.

## 1. The problem
A lawyer receives documents, searches for relevant law and checks two sides' conflicting payment claims. This is slow, and one misread date, amount or "not" changes the meaning.

Vaidh reads the files, searches a law library, compares both accounts, prepares meeting minutes and lets the user **open the source** of results. It does not decide who is telling the truth and is not legal advice.

**Example.** Client A says only INR 80,000 was received. The other side says INR 480,000 was paid, on 28 March in its original reply and on 30 March in its corrected reply. Client B is a separate dispute whose files stay private from Client A.

| Term | Meaning |
|---|---|
| Matter | One client's case folder |
| Petition / response | One side's request / the other side's reply |
| Judgment / statute | A court's decision / a written law |
| Claim | A statement to be checked against a cited sentence |

## 2. What the app does
| Tab | What you can do |
|---|---|
| Documents | Upload a PDF, compare extracted text with the page, click names, dates and amounts |
| Search & answer | Typed or petition question; Sparse, Dense and Hybrid search; reranker; graph evidence; short quoted answer |
| Compare & claims | Choose the petition and reply, see payment status, amount and date, switch reply version, check claims |
| Meeting minutes | Predicted roles, decisions, actions, owners and deadlines, linked to the transcript (Client A) |
| Results & reliability | Scores, training evidence, speed and memory, failure simulation |

## 3. How it works
1. **Read** (`ingest.py`): copies selectable PDF text, or uses Tesseract OCR for scanned pages. Entities are found with rules. Each file is identified by SHA-256; old versions are kept.
2. **Split** (`corpus.py`): the 244 records (1,000,000 words) become 8,269 passages with character positions. The text is not recleaned.
3. **Search** (`search.py`, `encoder.py`): Sparse is BM25 (words). Dense is cosine similarity of all-MiniLM-L6-v2 embeddings (meaning). Hybrid merges both lists by reciprocal rank fusion (k=60, top 100 each).
4. **Rerank** (`rerank.py`): a small trained linear model reorders up to 20 Hybrid candidates using 9 features.
5. **Graph** (`graph.py`): links over 12 public records, each link with supporting text, add evidence.
6. **Answer** (`answer.py`): picks sentences from the retrieved passages, or says the sources are not sufficient. Matching sentences from the selected client's own files are shown separately.
7. **Compare** (`compare.py`): rules extract payment fields and label a claim supported, unsupported or needs review.
8. **Minutes** (`meetings.py`): a fine-tuned MiniLM labels each statement with one of 12 roles.
9. **Safety** (`matters.py`, `config.py`): a client can open only its own private files; errors name the failed step and are logged.

## 4. Requirements
- Python 3.11. Run on Linux x86_64 (Python 3.11 and 3.13). Windows and macOS were not tested.
- CPU only. Developed on 2 cores and 8 GB RAM. No paid API, GPU or login.
- Tesseract OCR with English and Hindi.
- Internet for installing libraries, and once on first run to download the pretrained encoder (about 40 MB, checked by SHA-256).

## 5. Install and run
```bash
cd vaidh                                   # the folder that contains app.py
python3.11 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu   # smaller CPU build
pip install -r requirements.txt
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
streamlit run app.py
```
Open http://localhost:8501. On a slow connection add `--default-timeout=1000 --retries 10` to `pip install`.

The fine-tuned meeting model is shipped as a compressed difference from the pretrained encoder and is rebuilt automatically on first run.

**Where the data goes:** the supplied files are already in `data/` with the same paths as the student pack. The search index and trained models are included, so no training is needed to run the app.

**Reset the demo:** press **Reset demo data** in the left panel.

## 6. Reproduce the results (in this order)
| Command | What it does |
|---|---|
| `python scripts/build_index.py` | Passages and both indexes over all 244 records |
| `python scripts/build_graph.py` | Knowledge graph; also resets demo data |
| `python scripts/make_pairs.py` | 90 question-passage pairs and leakage checks |
| `python scripts/train_reranker.py` | Reranker configurations A and B |
| `python scripts/train_meeting.py` | Fine-tunes on 80 meetings, selects on 10 dev, scores 10 public_eval |
| `python scripts/evaluate.py` | Search, reranker, graph, claims, OCR, entity scores |
| `python scripts/benchmark.py` | Time and memory before and after one change |
| `python -m pytest -q` | Duplicate, correction, separation and failure tests (4) |

Preparation time on 2 CPU cores: about 30 minutes to rebuild and retrain everything. Running the app needs no rebuild.

These scripts overwrite the saved models and the files in `results/`.

**Loading the models:** the app reads `models/reranker/selection.json` to pick the reranker (`A_pointwise.pt` or `B_pairwise.pt`) and loads `models/meeting/finetuned.fp16.safetensors`.

## 7. Measured results
| Test | Result |
|---|---|
| Search, Recall@5 / MRR@5 (10 cases, passage level) | Sparse 0.40 / 0.27, Dense 0.30 / 0.22, Hybrid 0.40 / 0.30 |
| Reranker | A 0.40 / 0.325, B 0.40 / 0.333 |
| Graph, 3 cases | Off 0.667 / 0.50, on 0.667 / 0.40 |
| Meeting model, macro-F1 | About 0.06 before, 0.83 after fine-tuning |
| Claims C01-C09 | 9 of 9; only 2 of 6 on extra reworded claims |
| Entities | Precision 1.00, recall 0.897, F1 0.946 |
| OCR character error rate (2 synthetic pages) | English 0.0, Hindi 0.013 |
| Sparse search mean time, one change | 15.3 ms to 0.9 ms with identical top-5 lists |

**The one training change (ablation):** A learns from single pairs (pointwise logistic loss); B learns which of two passages should rank higher (pairwise, [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent)). The two tie on validation.

**If the corpus grows:** building the Dense index is expected to become the slowest step, where a GPU would help. This is an estimate.

## 8. Folder guide
| Path | Contents |
|---|---|
| `app.py` | The interface |
| `vaidh/` | Application code (section 3), `leakage.py` (keeps test cases out of training), `metrics.py` (scoring) |
| `scripts/` | Build, train, evaluate, benchmark |
| `tests/` | Scenario tests |
| `data/` | Supplied data |
| `training/` | Training pairs and entity expectations |
| `models/` | Encoder and checkpoints |
| `artifacts/` | Search index, graph, stored file copies |
| `results/`, `logs/` | Scores, predictions, diagnostics |
| `report.pdf` | Technical report (2 pages) |

## 9. Assumptions
- A passage matches if it is from the same document and text and covers at least 50% of the reference span. Document-level scores are reported too.
- "Needs review" never counts as correct.
- A corrected copy is recognised by the same client and the same file name apart from the `_vN` suffix. Identical bytes are not stored twice.
- A record with unknown court or date is left out only when that filter is set.
- The petition question is taken from its "requests research on whether ..." sentence, with a keyword fallback.
- Client separation is an owner filter, not a login. Do not host this publicly with real client files.

## 10. Limitations and unfinished work
- Relevance labels were assigned with an AI assistant; verification by the applicant is pending.
- Search usually finds the right case but not always the right paragraph.
- Answers are quoted sentences. The claim checker and payment extraction are rule-based and can miss new wording.
- Entity and payment extraction work on English patterns.
- The meeting data is synthetic, so real meetings may score lower.

## 11. Reused work and AI help
Pretrained all-MiniLM-L6-v2 (Apache-2.0; weights from the npm package `@lat.md/embed-minilm-fp16` 0.1.1, licence in `models/minilm/LICENSE`), PyTorch, Transformers, scikit-learn, SciPy, NetworkX, pypdfium2, Tesseract, Streamlit.

The code, training examples and documentation were written with an AI assistant (Claude).