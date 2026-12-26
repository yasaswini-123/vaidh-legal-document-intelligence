"""Split the supplied corpus into passages without altering its text (exact character offsets)."""
import functools, re
from .config import DATA, ART, read_jsonl

MAX_WORDS, MIN_WORDS = 170, 60
PARA = re.compile(r"[^\n]+(?:\n(?!\s*\n|\s*\d+\.\s)[^\n]+)*")   # blank line or numbered paragraph starts a unit
SENT = re.compile(r"(?<=[.?!;:])\s+(?=[A-Z(\"'0-9])")

def _units(text):
    for m in PARA.finditer(text):
        s, e = m.start(), m.end()
        if len(text[s:e].split()) <= MAX_WORDS:
            yield s, e
            continue
        start = s                              # long paragraph: cut at sentence ends
        cuts = [s + c.start() for c in SENT.finditer(text[s:e])] + [e]
        prev = start
        for c in cuts:
            if len(text[start:c].split()) > MAX_WORDS and prev > start:
                yield start, prev
                start = prev
            prev = c
        words = list(re.finditer(r"\S+", text[start:e]))   # hard cap if no punctuation
        for i in range(0, len(words), MAX_WORDS):
            w = words[i:i + MAX_WORDS]
            yield start + w[0].start(), start + w[-1].end()

def chunk(text):
    out, cur = [], None
    for s, e in _units(text):
        if cur and len(text[cur[0]:e].split()) <= MAX_WORDS and len(text[cur[0]:cur[1]].split()) < MIN_WORDS:
            cur = (cur[0], e)
        else:
            if cur: out.append(cur)
            cur = (s, e)
    if cur: out.append(cur)
    return out

@functools.lru_cache(maxsize=1)
def documents():
    return {d["document_id"]: d for d in read_jsonl(DATA / "clean_corpus" / "documents.jsonl")}

def pages_for(doc, s, e):
    return [p["page"] for p in doc.get("page_map") or [] if s < p["offset_end"] and e > p["offset_start"]]

def build_passages():
    rows = []
    for d in documents().values():
        for s, e in chunk(d["text"]):
            rows.append({"passage_id": f'{d["document_id"]}:{s}-{e}', "document_id": d["document_id"],
                         "offset_start": s, "offset_end": e, "pages": pages_for(d, s, e)})
    return rows
