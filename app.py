"""Vaidh: one local app for documents, legal search, comparison and meeting minutes. Run: streamlit run app.py"""
import hashlib
import html
import json
import re
import tempfile
from pathlib import Path

import pandas as pd
import pypdfium2 as pdfium
import streamlit as st
from streamlit import config as st_config

from vaidh.config import ROOT, DATA, ART, MODELS, RESULTS, TRAINING, LOGS, StepError, read_jsonl
from vaidh.search import Index, filters_of, tokenize
from vaidh.graph import graph_search
from vaidh.rerank import rerank_or_fallback
from vaidh.answer import answer, LIMITING
from vaidh.corpus import documents
from vaidh.ingest import import_file, entities, reset_demo
from vaidh.matters import MATTERS, visible_documents, current_version, set_current, open_citation, get_version
from vaidh.compare import payment_fields, check_claim, petition_question, sentences
from vaidh import meetings

CLIENTS = {"matter-a": "Client A (matter-a)", "matter-b": "Client B (matter-b)"}
METHODS = {"sparse": "Sparse (words)", "dense": "Dense (meaning)", "hybrid": "Hybrid (both)"}

st.set_page_config(page_title="Vaidh · Legal research", page_icon="⚖️", layout="wide")
# White theme set from this file, so no extra config file is needed (works even if the computer is in dark mode).
THEME = {"theme.base": "light", "theme.primaryColor": "#4f46e5", "theme.backgroundColor": "#ffffff",
         "theme.secondaryBackgroundColor": "#f5f7ff", "theme.textColor": "#1e293b", "client.toolbarMode": "minimal"}
if any(st_config.get_option(k) != v for k, v in THEME.items()):
    for k, v in THEME.items():
        st_config.set_option(k, v)
    st.rerun()

st.markdown("""<style>
.stApp {background: #ffffff;}
.block-container {padding-top: 3.2rem; max-width: 1200px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #eef2ff, #fdf4ff 55%, #ecfeff); border-right: 1px solid #e0e7ff;}
.hero {background: linear-gradient(110deg, #4f46e5, #7c3aed 55%, #db2777); color: #fff; border-radius: 18px; padding: 22px 28px; margin-bottom: 16px;
       box-shadow: 0 10px 24px #4f46e533;}
.hero h1 {color: #fff; font-size: 1.8rem; margin: 0; padding: 0;}
.hero p {margin: 6px 0 0; opacity: .95;}
.guide {border: 1px solid; border-left-width: 7px; border-radius: 12px; padding: 12px 18px; margin: 6px 0 14px; color: #1e293b;}
.guide b.t {display: block; font-size: 1.08rem; margin-bottom: 2px;}
.guide ol {margin: 6px 0 0 18px; padding: 0;}
.g-blue {background: #eff6ff; border-color: #3b82f6;} .g-violet {background: #f5f3ff; border-color: #8b5cf6;}
.g-teal {background: #f0fdfa; border-color: #14b8a6;} .g-orange {background: #fff7ed; border-color: #f97316;}
.g-pink {background: #fdf2f8; border-color: #ec4899;}
.chip {display: inline-block; border-radius: 999px; padding: 3px 11px; margin: 0 6px 6px 0; font-size: .78rem; font-weight: 600; border: 1px solid;}
.green {color: #15803d; background: #dcfce7;} .red {color: #b91c1c; background: #fee2e2;}
.amber {color: #b45309; background: #fef3c7;} .blue {color: #1d4ed8; background: #dbeafe;} .grey {color: #475569; background: #f1f5f9;}
.source {white-space: pre-wrap; background: #fffef7; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; max-height: 460px; overflow: auto; line-height: 1.6;}
.source mark {background: #fde047; padding: 1px 2px; border-radius: 3px;}
[data-testid="stMetric"] {background: linear-gradient(135deg, #eef2ff, #fdf2f8); border: 1px solid #e0e7ff; border-radius: 14px; padding: 12px 16px;}
[data-testid="stExpander"] details {border-radius: 12px; border-color: #e0e7ff;}
[data-testid="stExpander"] summary {background: #f8faff;}
[role="tablist"] {gap: 8px; flex-wrap: wrap; border-bottom: none !important;}
[role="tab"] {background: #eef2ff; border-radius: 10px; padding: 6px 16px !important; height: auto !important;}
[role="tab"] p {font-size: .95rem; font-weight: 600; color: #3730a3;}
[role="tab"][aria-selected="true"] {background: #4f46e5;}
[role="tab"][aria-selected="true"] p {color: #fff;}
[role="tab"] ~ div:not([role="tab"]), [data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator {display: none;}
.foot {text-align: center; color: #64748b; font-size: .8rem; border-top: 1px solid #e2e8f0; padding-top: 12px; margin-top: 28px;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def esc(text):
    return html.escape(str(text), quote=False).replace("$", "&#36;")


def plain(text):
    """Source text shown through st.markdown must not be read as markdown or maths."""
    return re.sub(r"([\\`*_\[\]$#~|<>])", r"\\\1", " ".join(str(text).split()))


def chip(label, colour="blue"):
    return f'<span class="chip {colour}">{esc(label)}</span>'


def chips(*items):
    st.markdown("".join(chip(*i) for i in items), unsafe_allow_html=True)


def guide(colour, title, what, steps):
    items = "".join(f"<li>{esc(x)}</li>" for x in steps)
    st.markdown(f'<div class="guide g-{colour}"><b class="t">{esc(title)}</b>{esc(what)}<ol>{items}</ol></div>', unsafe_allow_html=True)


def show_error(e):
    st.error(f"**Step `{e.step}` failed.** {e.message}\n\nDetails are saved in `logs/diagnostics.jsonl`.", icon="🚫")


@st.cache_resource
def get_index():
    return Index()                      # shared PUBLIC index only; nothing private is cached here


@st.cache_data
def page_image(path, page, digest):
    return pdfium.PdfDocument(path)[page - 1].render(scale=1.6).to_pil()


def mark(text, a, b):
    st.markdown(f'<div class="source">{esc(text[:a])}<mark>{esc(text[a:b])}</mark>{esc(text[b:])}</div>', unsafe_allow_html=True)


@st.dialog("Source", width="large")
def source_dialog(cite, matter):
    """Opens any citation. Client files go through open_citation, which enforces the selected client."""
    if "version_id" in cite:                                            # a client or processed PDF
        try:
            o = open_citation(matter, cite)
        except StepError as e:
            return show_error(e)
        page = cite.get("page", 1)
        chips((cite["document_id"], "blue"), (f"copy {cite['version_id']}", "grey"), (f"page {page}", "grey"))
        if o["newer_versions"]:
            st.warning(f"A newer copy exists ({', '.join(o['newer_versions'])}). This link still opens the original {cite['version_id']}.")
        left, right = st.columns(2)
        with left:
            st.caption("Extracted text (cited words are highlighted)")
            mark(o["text"], o["start"], o["end"])
        right.caption("Original page")
        right.image(page_image(str(o["path"]), page, o["path"].name))
    else:                                                               # a public corpus record
        d = documents()[cite["document_id"]]
        a0, b0 = cite["offset_start"], cite["offset_end"]
        st.markdown(f"**{plain(d['title'])}**")
        chips((d["document_type"], "blue"), (d["court"] or "court unknown", "grey"), (d["decision_date"] or "date unknown", "grey"))
        st.caption(f"{cite['document_id']} · characters {a0}-{b0}")
        a = max(0, a0 - 1500)
        mark(d["text"][a:b0 + 1500], a0 - a, b0 - a)
        for p in (d.get("page_map") or []):
            if a0 < p["offset_end"] and b0 > p["offset_start"]:
                path = ROOT / d["original_pdf"]
                st.image(page_image(str(path), p["page"], path.name), caption=f"Original PDF page {p['page']}")


def source_button(label, cite, matter, key):
    if st.button(label, key=key, icon=":material/open_in_new:"):
        source_dialog(cite, matter)


def passage_cite(passage_id):
    did, span = passage_id.rsplit(":", 1)
    a, b = span.split("-")
    return {"document_id": did, "offset_start": int(a), "offset_end": int(b)}


def title_of(passage_id):
    return documents()[passage_id.rsplit(":", 1)[0]]["title"]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def metric_table(averages):
    names = {"recall@5": "Recall@5 (passage)", "mrr@5": "MRR@5 (passage)", "doc_recall@5": "Recall@5 (document)", "doc_mrr@5": "MRR@5 (document)"}
    st.dataframe(pd.DataFrame(averages).T.rename(columns=names).style.format("{:.3f}"), width="stretch")


def per_question_table(per_question):
    rows = [{"question": q, "method": m, "recall@5": v["recall@5"], "mrr@5": v["mrr@5"]}
            for q, ms in per_question.items() for m, v in ms.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def result_orders(per_question, matter, key):
    """Saved top-5 order for one question; every row opens its source."""
    c1, c2 = st.columns(2)
    q = c1.selectbox("Question", list(per_question), key=f"{key}_q")
    m = c2.selectbox("Method", list(per_question[q]), key=f"{key}_m")
    row = per_question[q][m]
    for n, (pid, score) in enumerate(zip(row["top5"], row["scores"]), 1):
        a, b = st.columns([4, 1])
        a.markdown(f"**{n}.** {plain(title_of(pid)[:90])}  \n`{pid}` · score {score}")
        with b:
            source_button("Open", passage_cite(pid), matter, f"{key}_{q}_{m}_{n}")


def client_sentences(matter, question, limit=6):
    """Sentences from THIS client's current documents that share words or numbers with the question."""
    stop = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "is", "are", "do", "does", "what", "which", "it", "its",
            "this", "that", "be", "by", "with", "documents", "document", "state", "states"}
    asked = set(tokenize(question)) - stop
    wants_amount = bool(asked & {"amount", "paid", "payment", "much"})
    wants_date = bool(asked & {"date", "when", "paid", "payment"})
    found = []
    for did, d in visible_documents(matter).items():
        if d["matter_id"] != matter:
            continue
        ver = current_version(matter, did)
        rows = [(int(page), start, text, len(asked & (set(tokenize(text)) - stop)))
                for page, info in d["versions"][ver]["pages"].items() for start, text in sentences(info["text"])]
        about_it = any(r[3] >= 2 for r in rows)          # the file is about the thing asked
        if wants_amount and "invoice" in asked:          # "Has the invoice been paid?" shares only one word per sentence
            about_it = about_it or any("invoice" in tokenize(r[2]) for r in rows)
        for page, start, text, overlap in rows:
            money = wants_amount and "INR" in text and bool(re.search(r"\b(paid|received)\b", text))
            if not (overlap >= 2 or (about_it and money)):
                continue
            dated = wants_date and bool(re.search(r"\b20\d\d\b", text))
            found.append((overlap + 4 * money + (money and dated), did, ver, page, start, text))
    found.sort(key=lambda x: (-x[0], x[1], x[4]))
    return found[:limit]


def shared_copy(data):
    """(document_id, version, file names) if these exact bytes are already stored as a shared public file."""
    digest = hashlib.sha256(data).hexdigest()
    for did, d in visible_documents("matter-a").items():     # only public entries are returned below
        if d["matter_id"] == "public":
            for v, info in d["versions"].items():
                if info["sha256"] == digest:
                    return did, v, info["aliases"]
    return None


def answer_block(ans, matter, key):
    if not ans["sufficient"]:
        st.warning(ans["message"], icon="🤷")
        return
    st.caption(ans["message"])
    for n, s in enumerate(ans["sentences"], 1):
        with st.container(border=True):
            tags = [(f"[{n}]", "blue")] + ([("May limit the claim", "amber")] if s["may_limit"] else [])
            chips(*tags)
            st.markdown(plain(s["text"]))
            source_button(f"Open source [{n}] {s['title'][:60]}", s, matter, f"{key}_{n}")


if not (ART / "registry.json").exists():
    reset_demo()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("⚖️ Vaidh")
    matter = st.selectbox("Client folder", MATTERS, format_func=CLIENTS.get)
    if st.session_state.get("matter") != matter:            # drop every saved private result on a client switch
        for k in [k for k in st.session_state if k != "matter"]:
            del st.session_state[k]
        st.session_state["matter"] = matter
    st.success(f"Private folder open: **{CLIENTS[matter]}**", icon="🔒")
    st.caption("Public law is shared. Client files, minutes and saved results stay with their own client.")
    if st.button("Reset demo data", width="stretch"):
        reset_demo()
        st.rerun()
    st.divider()
    st.markdown("**System status**")
    ready = {"Search index": (ART / "passages.json").exists(), "Reranker model": (MODELS / "reranker" / "selection.json").exists(),
             "Meeting model": (MODELS / "meeting" / "finetuned.fp16.safetensors").exists()}
    for name, ok in ready.items():
        chips((f"{name}: {'ready' if ok else 'missing'}", "green" if ok else "red"))
    if not all(ready.values()):
        st.caption("Something is missing. See README.md for the setup commands.")
    st.divider()
    st.caption("Research aid only. Not legal advice.")

st.markdown(f'<div class="hero"><h1>Vaidh: legal research assistant</h1>'
            f'<p>Local app · every result opens its source · working in {esc(CLIENTS[matter])}</p></div>', unsafe_allow_html=True)

with st.expander("👋 New here? Quick start"):
    st.markdown("1. Pick a **client folder** in the left panel.\n2. Open **Documents** and check the extracted text.\n"
                "3. Open **Search & answer**, type a question and press **Search and answer**.\n"
                "4. Use **Compare & claims** and **Meeting minutes** for the client's own files.\n"
                "5. Press any **Open** button to see the exact source.")

tabs = st.tabs(["📄 Documents", "🔎 Search & answer", "⚖️ Compare & claims", "🗒️ Meeting minutes", "📊 Results & reliability"])

# ---------------------------------------------------------------- documents
with tabs[0]:
    guide("blue", "📄 Check the documents", "See each file beside the text the app read from it.",
          ["Choose a document, copy and page.", "Compare the extracted text with the page picture.", "Click a name, date or amount to see it highlighted."])
    with st.expander("➕ Add a PDF to this client folder"):
        up = st.file_uploader("Choose a PDF", type=["pdf"], key=f"up_{matter}")
        lang = st.radio("Language of the file", ["en", "hi"], horizontal=True, format_func={"en": "English", "hi": "Hindi"}.get)
        if st.button("Import file", type="primary", disabled=up is None):
            same = shared_copy(up.getvalue())
            if same:
                st.success(f"Identical content is already stored as a shared public file: {same[0]} {same[1]} "
                           f"(known file names: {', '.join(same[2])}). No second copy was made.")
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / Path(up.name).name
                    p.write_bytes(up.getvalue())
                    try:
                        decision, did, v = import_file(p, matter, lang=lang)
                        st.success({"identical_content": "Identical content is already stored (file name added as alias)",
                                    "corrected_copy": "Stored as a newer copy; the old copy is kept",
                                    "new_document": "New document stored"}[decision] + f": {did} {v}")
                    except StepError as e:
                        show_error(e)
    docs = visible_documents(matter)
    c1, c2, c3 = st.columns([3, 1, 1])
    did = c1.selectbox("Document", list(docs), key="doc")
    ver = c2.selectbox("Copy (version)", list(docs[did]["versions"]))
    info = docs[did]["versions"][ver]
    pg = c3.selectbox("Page", list(info["pages"]))
    page = info["pages"][pg]
    owner = docs[did]["matter_id"]
    chips((("Public, shared" if owner == "public" else f"Private: {CLIENTS.get(owner, owner)}"), "grey" if owner == "public" else "green"),
          (("Read from selectable PDF text" if page["method"] == "native" else "Read by OCR (page image)"), "blue"))
    if page.get("reason"):
        st.caption(f"Why this method: {page['reason']}")
    st.caption(f"SHA-256 {info['sha256'][:16]}… · file names: {', '.join(info['aliases'])}")
    left, right = st.columns(2)
    with right:
        st.markdown("**Visible page**")
        st.image(page_image(str(ROOT / info["path"]), int(pg), info["sha256"]))
    with left:
        st.markdown("**Extracted text** (compare it with the visible page)")
        st.text_area("Extracted text", page["text"], height=320, key=f"txt_{did}_{ver}_{pg}", label_visibility="collapsed")
        st.markdown("**Details found** (click one to see it highlighted in the source)")
        found = entities(page["text"])
        if not found:
            st.caption("No names, dates, amounts or reference numbers were found on this page.")
        cols = st.columns(2)
        for n, e in enumerate(found):
            cite = {"document_id": did, "version_id": ver, "page": int(pg), "offset_start": e["start"], "offset_end": e["end"]}
            if cols[n % 2].button(f"{e['label']}: {' '.join(e['text'].split())}", key=f"ent_{did}_{ver}_{pg}_{n}", width="stretch"):
                source_dialog(cite, matter)

# ---------------------------------------------------------------- search
with tabs[1]:
    guide("violet", "🔎 Ask a legal question", "Searches public judgments and Act extracts, then answers with quoted sentences.",
          ["Type a question, or take it from the client's petition.", "Set court, date or type only if needed.",
           "Press Search and answer, then open each source and read it."])
    try:
        ix = get_index()
    except StepError as e:
        show_error(e)
        ix = None
    if ix:
        cov = ix.coverage
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Public records", f"{cov['records']:,}")
        m2.metric("Words", f"{cov['words']:,}")
        m3.metric("In Sparse index", f"{cov['sparse_indexed']:,}", help="passages")
        m4.metric("In Dense index", f"{cov['dense_indexed']:,}", help="passages")
        with st.container(border=True):
            mode = st.radio("Question from", ["Typed", "Selected client's petition"], horizontal=True)
            if mode == "Typed":
                supplied = read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")
                pick = st.selectbox("Load a supplied test question (optional)",
                                    ["—"] + [q["query_id"] for q in supplied if q["input_type"] == "question"])
                q0 = next((q for q in supplied if q["query_id"] == pick), {})
                question = st.text_input("Your question", q0.get("question", ""), key=f"q_{pick}",
                                         placeholder="Example: Can a penalty clause be enforced without proof of loss?")
            else:
                q0, question = {"court": "Supreme Court of India"}, ""
                pets = [d for d in visible_documents(matter) if d.startswith(matter) and "petition" in d]
                if pets:
                    pv = current_version(matter, pets[0])
                    question = petition_question(get_version(matter, pets[0], pv)["pages"]["1"]["text"])
                    st.info(f"Question made from the petition, without typing: **{question}**")
                else:
                    st.warning("This client folder has no petition. Choose 'Typed' or switch the client.")
            c1, c2, c3 = st.columns(3)
            court = c1.selectbox("Court", [None, "Supreme Court of India"], index=1 if q0.get("court") else 0,
                                 format_func=lambda x: x or "Any court", key=f"court_{mode}_{q0.get('query_id')}")
            before = c2.text_input("Decided on or before (YYYY-MM-DD)", q0.get("decision_date_to") or "",
                                   key=f"date_{mode}_{q0.get('query_id')}")
            kinds = [None, "judgment", "statutory_extract"]
            kind = c3.selectbox("Document type", kinds, index=kinds.index(q0.get("document_type")),
                                format_func=lambda x: {None: "Any type", "judgment": "Judgment", "statutory_extract": "Act extract"}[x],
                                key=f"type_{mode}_{q0.get('query_id')}")
            method = st.radio("Search method", list(METHODS), index=2, horizontal=True, format_func=METHODS.get)
            c1, c2 = st.columns(2)
            use_rr = c1.checkbox("Hybrid + reranker", True, disabled=method != "hybrid", help="Trained model re-sorts the Hybrid results")
            use_graph = c2.checkbox("Graph evidence", False, disabled=method != "hybrid", help="Follows judgment → law section → Act links")
            go = st.button("Search and answer", type="primary", width="stretch")

        if go:
            st.session_state.pop("search", None)
            date = before.strip()
            if not question.strip():
                st.warning("Please type a question first.")
            elif date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                st.warning("Write the date as YYYY-MM-DD, for example 2020-12-31.")
            else:
                f = {"court": court, "decision_date_to": date or None, "document_type": kind}
                try:
                    with st.spinner("Searching…"):
                        note, paths = None, {}
                        if method == "hybrid" and use_graph:
                            cands, paths = graph_search(ix, question, 20, **f)
                        else:
                            cands = ix.search(question, method, 20, **f)
                        label = METHODS[method] + (" + graph" if paths else "")
                        if method == "hybrid" and use_rr:
                            cands, note = rerank_or_fallback(ix, question, cands)
                            label += "" if note else " + reranker"
                        res = [ix.result(i, s) for i, s in cands]
                        for r, (i, _) in zip(res, cands):
                            r["path"] = paths.get(i)
                        try:
                            ans = answer(question, res)
                        except StepError as e:
                            ans = {"sufficient": False, "sentences": [], "message": f"No answer produced: the '{e.step}' step failed."}
                    st.session_state["search"] = (question, res, ans, note, f, label)
                except StepError as e:
                    show_error(e)

        if "search" in st.session_state:
            asked, res, ans, note, f, label = st.session_state["search"]
            if note:
                st.warning(note)
            own_hits = client_sentences(matter, asked)
            if own_hits:
                st.subheader("From this client's own documents")
                st.caption("These are each party's statements, not verified facts or court findings.")
                for n, (_, d_id, ver, page, start, text) in enumerate(own_hits, 1):
                    with st.container(border=True):
                        chips((f"{d_id} · copy {ver}", "green"))
                        st.markdown(plain(text))
                        source_button(f"Open client source {n}", {"document_id": d_id, "version_id": ver, "page": page,
                                      "offset_start": start, "offset_end": start + len(text)}, matter, f"own_{n}")
            st.subheader("Short answer from public law (quoted from the sources)")
            st.caption(f"Question: {asked}")
            answer_block(ans, matter, "ans")
            st.subheader(f"Ranked paragraphs · {label}")
            applied = ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in f.items() if v) or "none"
            st.caption(f"Filters applied: {applied}. A record with unknown court or date is left out only when that filter is set.")
            if not res:
                st.info("No passage passed these filters. Remove the court, date or type filter and try again.")
            q_words = set(tokenize(asked))
            for n, r in enumerate(res[:8], 1):
                with st.expander(f"{n}. {r['title'][:80]} · {r['date'] or 'date unknown'} · score {r['score']}"
                                 + (" · via graph" if r["path"] else "")):
                    tags = [(r["type"], "blue"), (r["court"] or "court unknown", "grey")]
                    if LIMITING.search(r["text"]):
                        tags.append(("Has limiting words: read carefully", "amber"))
                    chips(*tags)
                    shared = sorted(q_words & set(tokenize(r["text"])))
                    st.caption(f"Question words in this passage: {', '.join(shared) or 'none (matched by meaning)'}. "
                               "A shared word alone does not show that the passage is relevant.")
                    if r["path"]:
                        st.markdown("**Graph path:** " + plain(" → ".join(r["path"]["path"])))
                        for link in r["path"]["links"]:
                            sup = link["support"]
                            st.caption(f"{link['relation']}. Supporting text in {sup['passage_id']}: “{plain(sup['text'])}”")
                    st.markdown(plain(r["text"]))
                    source_button("Open in source", r, matter, f"res{n}")

# ---------------------------------------------------------------- compare & claims
with tabs[2]:
    guide("teal", "⚖️ Compare both sides", "Shows what each party says about payment, and checks whether a citation supports a claim.",
          ["Choose the reply copy (v1 is the original, v2 the corrected one).", "Read the two boxes and open the sentences.",
           "Type a claim, pick the cited sentence and press Check claim."])
    mine = {k: d for k, d in visible_documents(matter).items() if d["matter_id"] == matter}
    replies = [k for k in mine if "response" in k]
    firsts = [k for k in mine if "petition" in k or "note" in k]
    if not replies or not firsts:
        st.info("This folder needs a petition (or note) and a reply.")
    else:
        def party(k):
            """Who wrote the file, read from its first line (for example 'ASTER COMPONENTS - PETITION')."""
            body = mine[k]["versions"][current_version(matter, k)]["pages"]["1"]["text"]
            return body.split("\n")[0].split(" - ")[0].strip().title()

        c1, c2 = st.columns(2)
        fid = c1.selectbox("Petition or note", list(mine), index=list(mine).index(firsts[0]), key=f"first_{matter}")
        rid = c2.selectbox("Reply", list(mine), index=list(mine).index(replies[0]), key=f"reply_{matter}")
        if fid == rid:
            st.warning("You chose the same file twice. Choose two different files to compare.")
        versions = list(mine[rid]["versions"])
        chosen = st.radio("Reply copy to use now", versions, index=versions.index(current_version(matter, rid)), horizontal=True)
        if chosen != current_version(matter, rid):
            set_current(matter, rid, chosen)
            st.rerun()
        st.caption("Old citations keep opening the copy they were taken from, with a notice that a newer copy exists.")
        st.info("These are **each party's own statements**. They are not verified payments or court findings.", icon="ℹ️")
        sides = [payment_fields(matter, fid), payment_fields(matter, rid)]
        for n_side, (col, side) in enumerate(zip(st.columns(2), sides)):
            with col.container(border=True):
                st.markdown(f"#### {plain(party(side['document_id']))} says")
                st.caption(f"{'Reply' if n_side else 'Petition or note'} · {side['document_id']} · copy {side['version_id']}")
                with st.expander("Read the full text"):
                    st.text(mine[side["document_id"]]["versions"][side["version_id"]]["pages"]["1"]["text"])
                for k, lab in (("status", "Payment status"), ("amount", "Amount paid or received"), ("date", "Date of that payment")):
                    v = side[k]
                    st.markdown(f"**{lab}:** {plain(v['value']) if v['value'] else '*missing (not stated)*'}")
                    if v["evidence"]:
                        source_button("Open sentence", v["evidence"], matter, f"cmp_{n_side}_{side['document_id']}_{k}")
        diff = [k for k in ("status", "amount", "date")
                if sides[0][k]["value"] and sides[1][k]["value"] and sides[0][k]["value"] != sides[1][k]["value"]]
        if diff:
            st.error(f"The two accounts disagree on: **{', '.join(diff)}**", icon="⚠️")

    st.subheader("Check what a citation supports")
    colour = {"supported": "green", "unsupported": "red", "needs review": "amber"}
    own = [(k, v) for k, d in mine.items() for v in d["versions"]]
    if own:
        with st.container(border=True):
            claim = st.text_input("Claim to check", key=f"claim_{matter}", placeholder="Example: The petitioner was paid in full.")
            doc_pick = st.selectbox("Cited document", own, format_func=lambda x: f"{x[0]} {x[1]}")
            text = get_version(matter, *doc_pick)["pages"]["1"]["text"]
            sent = st.selectbox("Cited sentence", list(sentences(text)), format_func=lambda x: " ".join(x[1].split())[:120])
            if st.button("Check claim", type="primary") and claim and sent:
                cite = {"document_id": doc_pick[0], "version_id": doc_pick[1], "page": 1, "offset_start": sent[0],
                        "offset_end": sent[0] + len(sent[1]), "exact_text": sent[1]}
                st.session_state["claim"] = (claim, cite, check_claim(matter, claim, cite))
            if "claim" in st.session_state:
                said, cite, r = st.session_state["claim"]
                chips((r["decision"].upper(), colour[r["decision"]]))
                st.markdown(f"“{plain(said)}” {plain(r['reason'])}")
                source_button("Open cited sentence", cite, matter, "claim_src")

    if st.button("Run the nine supplied cases (C01-C09)"):
        rows = []
        for c in read_jsonl(DATA / "references" / "claim_checks.jsonl"):
            if c["matter_id"] == matter:
                r = check_claim(matter, c["claim"], c["cited_evidence"])
                want = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
                rows.append({"case": c["claim_id"], "claim": c["claim"], "decision": r["decision"], "reason": r["reason"],
                             "expected": want, "cite": c["cited_evidence"]})
        st.session_state["nine"] = rows
    if "nine" in st.session_state:
        rows = st.session_state["nine"]
        if not rows:
            st.info("The supplied cases belong to Client A.")
        else:
            m = st.columns(4)
            m[0].metric("Correct", f"{sum(x['decision'] == x['expected'] for x in rows)}/{len(rows)}")
            for col, d in zip(m[1:], colour):
                col.metric(d.capitalize(), sum(x["decision"] == d for x in rows))
            st.caption("Expected answers are used only for scoring, never as input to the checker.")
            visible = visible_documents(matter)
            for x in rows:
                with st.expander(f"{x['case']} · {x['decision']} · {x['claim'][:80]}"):
                    chips((x["decision"].upper(), colour[x["decision"]]), (f"expected: {x['expected']}", "grey"))
                    st.markdown(f"**Claim:** {plain(x['claim'])}  \n**Reason:** {plain(x['reason'])}")
                    did_ = x["cite"]["document_id"]
                    if did_ in visible or did_ in documents():
                        source_button("Open cited source", x["cite"], matter, f"nine_{x['case']}")
                    else:
                        st.caption("The cited file is not in this client's folder, so it cannot be opened.")
            st.caption("Limitation: this is a rule-based checker built while looking at these nine cases. "
                       "On reworded claims it is much weaker (see the Results tab).")

# ---------------------------------------------------------------- meeting minutes
with tabs[3]:
    guide("orange", "🗒️ Meeting minutes", "Sorts the client's meeting into decisions, actions, risks and dates.",
          ["Open a section.", "Press Show in transcript to confirm a line.", "Check lines marked low confidence or changed."])
    available = meetings.meetings_for(matter)
    if not available:
        st.info("No meeting belongs to this client folder. Other clients' meetings are not accessible here.", icon="🔒")
    else:
        mid = st.selectbox("Meeting", [m["document_id"] for m in available])
        try:
            with st.spinner("Preparing minutes…"):
                mn = meetings.minutes(matter, mid)
        except StepError as e:
            show_error(e)
            mn = None
        if mn:
            chips((f"Meeting date {mn['meeting_date']}", "blue"), (mn["source_file"], "grey"), (f"{len(mn['all'])} statements", "grey"))
            st.caption("Roles are predicted by the fine-tuned model and can be wrong. Confirm each line against the transcript.")
            minutes_col, side_col = st.columns([3, 2])
            with minutes_col:
                for section, items in mn["sections"].items():
                    if not items:
                        continue
                    with st.expander(f"{section} ({len(items)})", expanded=section in ("Decisions", "Actions")):
                        for it in items:
                            with st.container(border=True):
                                tags = [(it["speaker"], "blue"), (it["turn_id"], "grey"), (f"{it['role']} {it['confidence']}", "grey")]
                                if it["confidence"] < 0.6:
                                    tags.append(("Low confidence", "amber"))
                                if it.get("revised_by"):
                                    tags.append(("Changed or cancelled later", "red"))
                                chips(*tags)
                                st.markdown(plain(it["text"]))
                                if it["role"] == "ACTION_ITEM":
                                    st.markdown(f"**Who:** {plain(it.get('owner'))} · **Deadline:** {plain(it.get('deadline'))}")
                                if it.get("revised_by"):
                                    st.markdown(f"⚠️ Possibly revised by: *{plain(it['revised_by']['text'])}*")
                                if st.button("Show in transcript", key=f"m_{it['span_id']}_{section}"):
                                    st.session_state["span"] = (it["offset_start"], it["offset_end"])
            with side_col:
                st.markdown("**Transcript source**")
                transcript = (ROOT / "data" / mn["source_file"].split("data/")[-1]).read_text(encoding="utf-8")
                if "span" in st.session_state:
                    a, b = st.session_state["span"]
                    mark(transcript[max(0, a - 400):b + 400], a - max(0, a - 400), b - max(0, a - 400))
                else:
                    st.caption("Press 'Show in transcript' on any line to see it highlighted here.")
                with st.expander("Full transcript"):
                    st.text(transcript)
                st.markdown("**This client's documents**")
                for k, d in visible_documents(matter).items():
                    if d["matter_id"] == matter:
                        v = current_version(matter, k)
                        body = d["versions"][v]["pages"]["1"]["text"]
                        source_button(f"{k} {v}", {"document_id": k, "version_id": v, "page": 1, "offset_start": 0,
                                                   "offset_end": len(body.split("\n")[0])}, matter, f"md_{k}")

# ---------------------------------------------------------------- results & reliability
with tabs[4]:
    guide("pink", "📊 Scores and tests", "Saved test results, training evidence, limitations and failure tests.",
          ["Pick a topic below.", "Read the limitation under each result.", "Use Speed & failures to test an error message."])
    search_r, rerank_r, graph_r, meeting_r, checks_r, system_r = st.tabs(
        ["Search", "Reranker", "Graph", "Meeting model", "Claims · OCR · entities", "Speed & failures"])
    others = [m for m in MATTERS if m != matter]

    with search_r:
        d = load("search_eval.json")
        if d:
            st.subheader("Sparse vs Dense vs Hybrid on the ten public cases")
            metric_table(d["averages"])
            st.caption("Higher is better. 'Document' counts the right judgment or Act; 'passage' needs the right paragraph. "
                       "Limitation: the right document is usually found, the exact paragraph often is not.")
            with st.expander("Per-question scores"):
                per_question_table(d["per_question"])
            with st.expander("Result order (open any result)"):
                result_orders(d["per_question"], matter, "so")
        else:
            st.info("Not created yet. Run: python scripts/evaluate.py")

    with rerank_r:
        d, t = load("rerank_eval.json"), load("reranker_training.json")
        if d and t:
            st.subheader("Hybrid vs two trained rerankers")
            metric_table(d["averages"])
            st.success(f"Chosen on validation before public testing: **{t['preferred']}** "
                       f"({t['train_rows']} training rows, {t['validation_rows']} validation rows).")
            st.caption("A = pointwise training, B = pairwise training (the one change tested). Both tie on validation, "
                       "so public scores were not used to choose. The gain over Hybrid is small.")
            with st.expander("Per-question scores"):
                per_question_table(d["per_question"])
            with st.expander("Result orders: Hybrid, A and B (open any result)"):
                result_orders(d["per_question"], matter, "ro")
            st.markdown("**Training evidence**")
            with st.expander("Checked question-passage pairs"):
                pairs = read_jsonl(TRAINING / "relevance_pairs.jsonl")
                st.caption(f"{len(pairs)} rows · {len({p['question_id'] for p in pairs})} questions. Labels were made with AI help; "
                           "check every label before submitting.")
                st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")
            with st.expander("Settings, learned weights and training log"):
                st.dataframe(pd.DataFrame({k: {**c["chosen"], "objective": c["objective"]} for k, c in t["configs"].items()}).T.astype(str),
                             width="stretch")
                st.markdown("Weight given to each feature")
                st.dataframe(pd.DataFrame({k: c["weights"] for k, c in t["configs"].items()}), width="stretch")
                for k, log in t["training_log"].items():
                    st.markdown(f"Training log: {k}")
                    st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch")
            with st.expander("Validation predictions"):
                for k, preds in t["validation_predictions"].items():
                    st.markdown(f"**{k}**")
                    st.dataframe(pd.DataFrame(preds), hide_index=True, width="stretch")
            saved = sorted(p.name for p in (MODELS / "reranker").glob("*"))
            st.caption(f"Saved models in models/reranker: {', '.join(saved)}. To train again: "
                       "python scripts/make_pairs.py, then python scripts/train_reranker.py")
        else:
            st.info("Not created yet. Run: python scripts/train_reranker.py and python scripts/evaluate.py")

    with graph_r:
        d = load("graph_eval.json")
        if d:
            st.subheader("Graph off vs on (Q01, Q04, Q09)")
            metric_table(d["averages"])
            st.caption("Mixed result: the graph ranks the right document higher, but the exact paragraph lower.")
            with st.expander("Per-question scores and result order"):
                per_question_table(d["per_question"])
                result_orders(d["per_question"], matter, "go")
            st.markdown("**Same answer feature, graph off and on**")
            q = st.selectbox("Graph test question", list(d["detail"]))
            for col, k, name in zip(st.columns(2), ("answer_off", "answer_on"), ("Graph OFF", "Graph ON")):
                with col:
                    st.markdown(f"#### {name}")
                    st.caption(d["detail"][q][k]["message"])
                    for n, s in enumerate(d["detail"][q][k]["sentences"], 1):
                        with st.container(border=True):
                            st.markdown(plain(s["text"]))
                            source_button(f"Open [{n}]", s, matter, f"g_{q}_{k}_{n}")
            paths = d["detail"][q]["paths"]
            st.markdown("**Examined paths and their evidence**")
            if not paths:
                st.warning("No graph link was found for this question, so the answer does not change.")
            for n, p in enumerate(paths, 1):
                with st.expander(f"Path {n}: {' → '.join(p['path'])[:110]}"):
                    st.markdown(plain(" → ".join(p["path"])))
                    for link in p["links"]:
                        sup = link["support"]
                        st.caption(f"{link['relation']}: “{plain(sup['text'])}”")
                        source_button("Open supporting passage", passage_cite(sup["passage_id"]), matter,
                                      f"gp_{q}_{n}_{sup['passage_id']}_{link['relation']}")
        else:
            st.info("Not created yet. Run: python scripts/evaluate.py")

    with meeting_r:
        d = load("meeting_results.json")
        if d:
            st.subheader("Meeting role model: before and after training")
            a, b = d["initial_public_eval"]["macro_f1"], d["finetuned_public_eval"]["macro_f1"]
            m1, m2 = st.columns(2)
            m1.metric("Macro-F1 before training", f"{a:.3f}")
            m2.metric("Macro-F1 after training", f"{b:.3f}", f"{b - a:+.3f}")
            st.caption("Same 10 public_eval meetings. The 'before' model has a new, untrained 12-role head.")
            st.dataframe(pd.concat({lab: pd.DataFrame(d[f"{k}_public_eval"]["per_class"]).T
                                    for lab, k in (("before", "initial"), ("after", "finetuned"))}, axis=1), width="stretch")
            with st.expander("Settings and training log"):
                st.json(d["settings"])
                st.dataframe(pd.DataFrame(d["log"]), hide_index=True, width="stretch")
            preds = load("meeting_predictions.json")
            if preds:
                with st.expander("Errors after training (predictions)"):
                    hidden = {m["document_id"] for o in others for m in meetings.meetings_for(o)}   # keep other clients' text private
                    wrong = [r for r in preds["finetuned_public_eval"] if r["gold"] != r["pred"] and r["meeting_id"] not in hidden]
                    st.caption(f"{len(wrong)} wrong predictions shown. Meetings of other clients are hidden.")
                    st.dataframe(pd.DataFrame(wrong), hide_index=True, width="stretch")
            st.caption("Limitation: the meetings are synthetic and similar in style, so real meetings will likely score lower.")
        else:
            st.info("Not created yet. Run: python scripts/train_meeting.py")

    with checks_r:
        d = load("claims_eval.json")
        if d:
            st.subheader("Claim checking (C01-C09)")
            m = st.columns(3)
            m[0].metric("Accuracy", f"{d['accuracy']:.0%}")
            m[1].metric("False acceptance", f"{d['false_acceptance_rate']:.0%}")
            m[2].metric("Decisions", " / ".join(str(v) for v in d["counts"].values()), help=" / ".join(d["counts"]))
            probe = load("claims_extra_probe.json")
            if probe:
                st.warning(f"Extra test with new wording: only {probe['correct']} of {probe['total']} correct. "
                           "Always read the cited passage.")
        d = load("ocr_eval.json")
        if d:
            st.subheader("OCR on the synthetic scans")
            st.dataframe(pd.DataFrame([{"page": p["document"], "characters": p["reference_chars"], "errors": p["errors"],
                                        "character error rate": p["cer"]} for p in d["pages"]]), hide_index=True, width="stretch")
            st.caption("Sample: 2 clean synthetic pages only. Hindi mistakes are in the invoice code; real scans will be harder.")
        d = load("ner_eval.json")
        if d:
            st.subheader("Names, dates, amounts and references")
            m = st.columns(4)
            m[0].metric("Precision", f"{d['precision']:.2f}")
            m[1].metric("Recall", f"{d['recall']:.2f}")
            m[2].metric("F1", f"{d['f1']:.2f}")
            m[3].metric("Checked items", d["expected"], help=f"{d['documents']} documents")
            st.caption("Error: internal reference codes written without a label are missed.")
            own_errors = [e for e in d["errors"] if not any(e["document"].startswith(o) for o in others)]
            for e in own_errors:
                st.markdown(f"- {plain(e['document'])}: missed {plain(', '.join(x[1] for x in e['missed']) or 'nothing')}")

    with system_r:
        d = load("benchmark.json")
        if d:
            st.subheader("Speed and memory: before and after one change")
            st.dataframe(pd.DataFrame(d["rows"]), hide_index=True, width="stretch")
            st.caption(d["note"])
        st.markdown("**If the collection grows:** building the Dense index (embedding every passage) is likely to become slow first, "
                    "and a GPU would help there. Sparse search is already fast on the CPU. This is an estimate; only Sparse search was timed.")
        st.subheader("Simulate a failure")
        c1, c2 = st.columns(2)
        if c1.button("Import a deliberately unreadable file", width="stretch"):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "broken.pdf"
                p.write_bytes(b"%PDF-1.4 this is not a real pdf")
                try:
                    import_file(p, matter)
                except StepError as e:
                    show_error(e)
        if c2.button("Make the reranker unavailable", width="stretch"):
            try:
                ix2 = get_index()
                base = ix2.search("penalty for breach of contract", "hybrid", 5)
                _, note = rerank_or_fallback(ix2, "penalty for breach of contract", base, name="missing_model")
                st.warning(note)
            except StepError as e:
                show_error(e)
        log = LOGS / "diagnostics.jsonl"
        if log.exists():
            st.markdown("**Diagnostic log (latest lines)**")
            lines = [x for x in log.read_text(encoding="utf-8").splitlines() if not any(o in x for o in others)]
            st.code("\n".join(lines[-8:]) or "No entries yet.", language="json")

st.markdown('<div class="foot">Vaidh · local legal research aid · check every result against its source · not legal advice</div>', unsafe_allow_html=True)