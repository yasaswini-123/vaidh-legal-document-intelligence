"""Task 4 part 1: extract payment statements from the selected documents and check claims against citations."""
import re, unicodedata
from datetime import datetime
from .config import DATA, StepError
from .corpus import documents
from .ingest import entities
from .matters import get_version, current_version

FULL = re.compile(r"completed in full|paid in full|fully (?:paid|settled)|full payment was", re.I)
PART = re.compile(r"received only|partial(?:ly)?|remains? unpaid|not been fully paid", re.I)
MONEY_PAID = re.compile(r"\b(?:paid|received)\b", re.I)

def sentences(text):
    for m in re.finditer(r"(?:(?<=\.\s)|^)(?!P\d\.|R\d\.|B\d\.)\S.*?(?:\.(?=\s|$)|\Z)", text, re.S):
        s = m.group()
        lead = re.match(r"(?:[PRB]\d\.\s+)", s)
        yield m.start() + (lead.end() if lead else 0), s[lead.end() if lead else 0:]

def iso(d):
    for f in ("%d %B %Y", "%d %B, %Y"):
        try:
            return datetime.strptime(" ".join(d.split()), f).date().isoformat()
        except ValueError:
            pass
    return d

def payment_fields(matter_id, document_id, version_id=None):
    """status / amount actually paid / date of that payment. Unstated values stay None ('missing')."""
    version_id = version_id or current_version(matter_id, document_id)
    text = get_version(matter_id, document_id, version_id)["pages"]["1"]["text"]
    def cite(start, s):
        return {"document_id": document_id, "version_id": version_id, "page": 1, "offset_start": start,
                "offset_end": start + len(s), "quote": s}
    out = {k: {"value": None, "evidence": None} for k in ("status", "amount", "date")}
    for start, s in sentences(text):
        flat = " ".join(s.split())
        if out["status"]["value"] is None and (FULL.search(flat) or PART.search(flat)):
            out["status"] = {"value": "fully paid (asserted)" if FULL.search(flat) else "partially paid (asserted)", "evidence": cite(start, s)}
        if out["amount"]["value"] is None and MONEY_PAID.search(flat) and not re.search(r"does not|unpaid|due|issued", flat):
            found = entities(flat)
            amounts = [e for e in found if e["label"] == "AMOUNT"]
            if amounts:
                out["amount"] = {"value": amounts[0]["text"], "evidence": cite(start, s)}
                dates = [e for e in found if e["label"] == "DATE"]      # only a date in the SAME payment sentence
                if dates:
                    out["date"] = {"value": iso(dates[0]["text"]), "evidence": cite(start, s)}
    return {"document_id": document_id, "version_id": version_id, **out}

# ---------- claim checking ----------
SYN = {"reply": "response", "says": "states", "said": "states", "asserts": "states", "state": "states", "respondent": "response",
       "petitioner": "petition"}
WORD_STOP = set("the a an that was were is are of on in only it its has have had and or to by matter".split())

def _words(t):
    return {SYN.get(w, w) for w in re.findall(r"[a-z]+", t.lower().replace("ﬁ", "fi")) if w not in WORD_STOP}

def _values(t, label):
    out = set()
    for e in entities(t):
        if e["label"] == label:
            v = " ".join(e["text"].split())
            out.add(iso(v) if label == "DATE" else re.sub(r"\D", "", v.split(".00")[0]))
    return out

def resolve_evidence(matter_id, ev):
    """Return (text, is_court_record, header) for the cited passage, enforcing the selected client's scope."""
    if ev["document_id"] in documents():
        d = documents()[ev["document_id"]]
        return d["text"][ev["offset_start"]:ev["offset_end"]], d["document_type"] == "judgment", d["title"]
    info = get_version(matter_id, ev["document_id"], ev["version_id"])
    page = info["pages"][str(ev.get("page", 1))]["text"]
    quote = page[ev["offset_start"]:ev["offset_end"]]
    nf = lambda t: " ".join(unicodedata.normalize("NFKC", t).split())   # the "fi" ligature differs between extractors
    want = unicodedata.normalize("NFKC", ev.get("exact_text", quote))
    if nf(quote) != nf(want):     # offsets drifted: find the quoted words
        m = re.search(r"\s+".join(map(re.escape, want.split())), page)
        if not m:
            return None, False, ""
        quote = m.group()
    return quote, False, page.split("\n")[0]

def check_claim(matter_id, claim, evidence):
    """supported / unsupported / needs review. Never receives the expected answer."""
    def out(decision, reason):
        return {"decision": decision, "reason": reason}
    try:
        passage, court, header = resolve_evidence(matter_id, evidence)
    except StepError:
        return out("unsupported", "The cited source is not available to this client, so it cannot support the claim. Its text is not shown.")
    if passage is None:
        return out("needs review", "The quoted words could not be located in the cited version.")
    c, p = claim.lower(), " ".join(passage.split()).lower().replace("ﬁ", "fi")
    if re.search(r"\bcourt (?:found|held|ruled|decided)", c) and not court:
        return out("unsupported", "The claim attributes a finding to a court; the cited source is a party's statement.")
    if re.search(r"parties (?:agree|accept)", c) and re.search(r"dispute|denies|alleg", p):
        return out("unsupported", "The passage shows disagreement, not agreement between the parties.")
    missing = re.search(r"(?:does not|not) (?:state|record)\w*.{0,20}date", p)
    if missing and _values(claim, "DATE"):
        return out("unsupported", "The passage says the date is not stated, so it cannot establish one.")
    if re.search(r"\b(?:establishes|proves)\b", c) and not court:
        return out("unsupported", "A party document records assertions; it does not establish the fact.")
    for label, name in (("AMOUNT", "amount"), ("DATE", "date")):
        absent = _values(claim, label) - _values(passage, label)
        if absent:
            return out("unsupported", f"The claimed {name} {sorted(absent)} is not in the cited passage (it states {sorted(_values(passage, label)) or 'none'}).")
    names = [n for n in re.findall(r"\b[A-Z][a-z]+ (?:Components|Assemblies|Trading|Devices)\b", claim) if n.lower() not in (p + " " + header.lower())]
    if names:
        return out("unsupported", f"The cited passage never mentions {', '.join(sorted(set(names)))}.")
    if bool(re.search(r"\bnot\b|\bnever\b", c)) != bool(re.search(r"\bnot\b|\bnever\b", p)):
        return out("needs review", "The claim and passage differ in negation.")
    cw = _words(claim); cover = len(cw & _words(passage + " " + header)) / max(1, len(cw))
    if cover >= 0.7:
        return out("supported", f"Amounts and dates match and {cover:.0%} of the claim's words appear in the passage. This supports it as an assertion only.")
    if cover < 0.35:
        return out("unsupported", f"Only {cover:.0%} of the claim's words appear in the passage.")
    return out("needs review", f"Partial overlap ({cover:.0%}); a lawyer should read the passage.")

def petition_question(text):
    """Derive the research question from the petition text itself (no typing)."""
    flat = " ".join(text.replace("ﬁ", "fi").split())
    m = re.search(r"requests research on whether (.+?)\.", flat)
    if m:
        body = re.sub(r"\bprevents\b", "prevent", m.group(1))
        q = f"Does {body}?"
    else:
        key = [k for k in ("no-dues certificate", "penalty", "arbitration", "limitation", "compensation") if k in flat.lower()]
        q = f"What is the law on {' and '.join(key)}?" if key else "What legal relief is available on the facts stated in this petition?"
    return q
