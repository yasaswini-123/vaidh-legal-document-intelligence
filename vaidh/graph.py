"""Task 2 part 2: small knowledge graph with a supporting passage on every edge, used to add evidence."""
import json, re, functools
from collections import Counter
import networkx as nx
from .config import ART, write_json, read_jsonl, DATA
from .search import filters_of, RRF_K
from .metrics import references

ACTS = {  # canonical name -> (pattern, statute extract record or None). Different years stay different nodes.
    "Indian Contract Act, 1872": (r"(?:Indian )?Contract Act", "statute-contract-extract"),
    "Arbitration and Conciliation Act, 1996": (r"Arbitration and Conciliation Act,? ?1996|1996 Act", "statute-arbitration-extract"),
    "Arbitration Act, 1940": (r"Arbitration Act,? ?1940|1940 Act", None),
    "Limitation Act, 1963": (r"Limitation Act(?:,? ?1963)?", "statute-limitation-extract"),
}
SEC = re.compile(r"\b(?:[Ss]ections?|[Ss]ec\.|[Ss]\.)\s*(\d{1,3}[A-Z]?)\b")

def section_mentions(text, window=90):
    """(act, section, start, end) only when an Act is named next to the number; bare numbers stay unlinked."""
    out, ambiguous = [], 0
    for m in SEC.finditer(text):
        near = text[m.start(): m.end() + window]
        hits = [(h.start(), act) for act, (pat, _) in ACTS.items() for h in [re.search(pat, near)] if h]
        if not hits:
            ambiguous += 1
            continue
        out.append((min(hits)[1], m.group(1), m.start(), m.end()))
    return out, ambiguous

def select_records(ix, n=12):
    """Records for cases Q01, Q04, Q09: their reference documents, then Hybrid's top records."""
    qs = {q["query_id"]: q for q in read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")}
    chosen = [r["document_id"] for q in ("Q01", "Q04", "Q09") for r in references()[q]]
    chosen += [ix.passages[i]["document_id"] for q in ("Q01", "Q04", "Q09")
               for i, _ in ix.search(qs[q]["question"], "hybrid", 20, **filters_of(qs[q]))]
    chosen += [ix.passages[i]["document_id"] for q in ("Q01", "Q04", "Q09")
               for i, _ in ix.search(qs[q]["question"], "hybrid", 100, court="Supreme Court of India")]
    chosen = list(dict.fromkeys(chosen))[:n]
    if "statute-contract-extract" not in chosen:
        chosen[-1] = "statute-contract-extract"
    return chosen

def build_graph(ix):
    records = select_records(ix); edges, ambiguous = [], 0
    def support(i, s, e):
        p = ix.passages[i]; t = ix.text(i)
        a, b = max(0, s - 120), min(len(t), e + 160)
        return {"passage_id": p["passage_id"], "document_id": p["document_id"],
                "offset_start": p["offset_start"] + a, "offset_end": p["offset_start"] + b, "text": t[a:b]}
    names = {d: re.split(r"\s+(?:vs\.?|v\.)\s+", ix.docs[d]["title"], flags=re.I) for d in records}
    for i, p in enumerate(ix.passages):
        d = p["document_id"]
        if d not in records:
            continue
        t = ix.text(i)
        if ix.docs[d]["document_type"] == "judgment":
            found, amb = section_mentions(t); ambiguous += amb
            for act, sec, s, e in found:
                edges.append((f"doc:{d}", f"section:{act} s.{sec}", "mentions_section", support(i, s, e)))
            for o, parts in names.items():          # case citation: both party names must appear together
                if o != d and len(parts) == 2 and min(map(len, parts)) > 4:
                    m = re.search(re.escape(parts[0][:25]) + r".{0,20}?\bv(?:s?\.?|ersus)\s+" + re.escape(parts[1][:12]), t, re.I)
                    if m:
                        edges.append((f"doc:{d}", f"doc:{o}", "cites", support(i, m.start(), m.end())))
        else:
            for act, (_, rec) in ACTS.items():
                if rec != d:
                    continue
                for m in re.finditer(r"(?m)^\s*(?:\d\[)?(\d{1,3}[A-Z]?)\.\s+[A-Z\[]", t):
                    edges.append((f"section:{act} s.{m.group(1)}", f"passage:{p['passage_id']}", "text_in_extract",
                                  support(i, m.start(), m.end())))
    seen, unique = set(), []
    for a, b, rel, sup in edges:
        if (a, b, rel) not in seen:
            seen.add((a, b, rel)); unique.append({"source": a, "target": b, "relation": rel, "support": sup})
    g = {"records": records, "edges": unique, "ambiguous_section_mentions_not_linked": ambiguous}
    write_json(ART / "graph.json", g)
    return g

@functools.lru_cache(maxsize=1)
def load_graph():
    raw = json.loads((ART / "graph.json").read_text(encoding="utf-8"))
    g = nx.DiGraph()
    for e in raw["edges"]:
        g.add_edge(e["source"], e["target"], relation=e["relation"], support=e["support"])
    return g, raw

def graph_candidates(ix, q, seeds, mask, limit=10):
    """Follow links from sections named in the question or in the top seed passages."""
    g, raw = load_graph()
    named = {m.group(1) for m in SEC.finditer(q)}
    wanted = Counter()
    for n in g.nodes:
        if n.startswith("section:") and n.rsplit("s.", 1)[1] in named:
            wanted[n] += 3
    for i, _ in seeds[:5]:
        did = ix.passages[i]["document_id"]
        if did in raw["records"]:
            for act, sec, *_ in section_mentions(ix.text(i))[0]:
                if f"section:{act} s.{sec}" in g:
                    wanted[f"section:{act} s.{sec}"] += 1
    paths = {}
    for node, w in wanted.most_common(4):
        for target in g.successors(node):
            if target.startswith("passage:"):
                i = ix.by_id[target[8:]]
                if mask[i]:
                    via = next((u for u in g.predecessors(node)), None)
                    paths[i] = {"weight": w, "path": [via, node, target] if via else [node, target],
                                "links": ([g[via][node]] if via else []) + [g[node][target]]}
        for source in g.predecessors(node):          # other judgments' passages that mention the same section
            sup = g[source][node]["support"]; i = ix.by_id[sup["passage_id"]]
            if mask[i] and i not in paths:
                paths[i] = {"weight": w * 0.5, "path": [node, source], "links": [g[source][node]]}
    sims = ix.dense_scores(q)
    order = sorted(paths, key=lambda i: (-paths[i]["weight"], -sims[i]))[:limit]
    return order, paths

def graph_search(ix, q, k=20, **filters):
    base = ix.search(q, "hybrid", 100, **filters)
    order, paths = graph_candidates(ix, q, base, ix.allowed(**filters))
    fused = Counter({i: 1 / (RRF_K + r) for r, (i, _) in enumerate(base, 1)})
    for r, i in enumerate(order, 1):
        fused[i] += 1 / (RRF_K + r)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k], {i: paths[i] for i in order}
